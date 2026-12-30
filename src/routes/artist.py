"""Artist detail routes."""

from datetime import date, timedelta
from typing import Annotated

import numpy as np
import polars as pl
from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, Response

from src.api.client import SoundchartsAPIError
from src.data.cache import ArtistData
from src.data.events import EVENT_LABELS, Event, EventKind
from src.data.sources import SOURCES, metric_label
from src.dependencies import ArtistUuid, CacheDep, ClientDep, CredentialsDep, StorageDep
from src.forecast.features import MIN_TARGET_POINTS, ForecastInputs, build_inputs, parse_custom_covariates
from src.forecast.models import DEFAULT_MODEL, MAX_HORIZON, list_models
from src.forecast.service import run_backtest, run_forecast
from src.templating import templates

# These routes are plain functions on purpose: FastAPI runs them in a thread, so a long
# forecast or a slow API does not freeze the rest of the application.
router = APIRouter()

MAX_CSV_BYTES = 2_000_000
RAW_ROWS_SHOWN = 100


def _error(request: Request, message: str, status_code: int = 422) -> HTMLResponse:
    return templates.TemplateResponse(
        request, "partials/error_partial.html", {"error": message}, status_code=status_code
    )


def _days(value: str) -> int | None:
    """Read a period from a form: a number of days, or "max"."""
    if value in ("", "max"):
        return None
    if value.isdigit() and int(value) > 0:
        return int(value)
    raise ValueError("Période invalide")


@router.get("/{uuid}", response_class=HTMLResponse)
def artist_page(request: Request, uuid: ArtistUuid, client: ClientDep, cache: CacheDep):
    """Render artist detail page."""
    artist = cache.storage.get_metadata(uuid)
    if artist is None:
        try:
            artist = cache.ensure_artist_metadata(client.get_artist_by_uuid(uuid))
        except SoundchartsAPIError as e:
            code = 404 if e.status_code == 404 else 502
            return templates.TemplateResponse(
                request, "error.html", {"error": e.message, "code": code}, status_code=code
            )
    fetched = {key for key in SOURCES if cache.storage.get_coverage(uuid, key)}
    return templates.TemplateResponse(
        request,
        "artist.html",
        {
            "artist": artist,
            "sources": SOURCES.values(),
            "chosen": fetched or {key for key, source in SOURCES.items() if source.default},
            "refresh_cost": cache.refresh_cost(uuid),
        },
    )


@router.get("/{uuid}/data", response_class=HTMLResponse)
def cached_artist_data(request: Request, uuid: ArtistUuid, cache: CacheDep):
    """Show what is already on disk, without calling the API (HTMX partial)."""
    data = cache.read(uuid)
    if data.frame.is_empty():
        return _error(request, "Aucune donnée en cache pour cet artiste.")
    return _data_partial(request, uuid, data, "max")


@router.post("/{uuid}/load-data", response_class=HTMLResponse)
def load_artist_data(
    request: Request,
    uuid: ArtistUuid,
    cache: CacheDep,
    lookback: Annotated[str, Form()] = "max",
    sources: Annotated[list[str] | None, Form()] = None,
    force_refresh: Annotated[bool, Form()] = False,
):
    """Load artist data (HTMX partial)."""
    try:
        data = cache.load(uuid, _days(lookback), sources=sources or [], force_refresh=force_refresh)
    except ValueError as e:
        return _error(request, str(e))
    if data.frame.is_empty():
        return _error(request, " ; ".join(data.warnings) or "Soundcharts n'a aucune donnée pour cet artiste.")
    return _data_partial(request, uuid, data, lookback)


def _data_partial(request: Request, uuid: str, data: ArtistData, lookback: str) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "partials/artist_data.html",
        {
            "uuid": uuid,
            "lookback": lookback,
            "warnings": data.warnings,
            "models": list_models(),
            "default_model": DEFAULT_MODEL,
            "max_horizon": MAX_HORIZON,
            **_summary(data.frame),
            **_events_context(uuid, data),
        },
    )


def _summary(frame: pl.DataFrame) -> dict:
    """Latest values, chart data and raw rows."""
    metrics = []
    for column in frame.columns[1:]:
        series = frame.select("date", column).drop_nulls()
        if series.is_empty():
            continue
        last_date, last = series.row(-1)
        month_ago = series.filter(pl.col("date") <= last_date - timedelta(days=30))
        reference = month_ago[column][-1] if len(month_ago) else None
        metrics.append(
            {
                "column": column,
                "label": metric_label(column),
                "points": len(series),
                "first_date": series["date"][0],
                "last_date": last_date,
                "last": last,
                "change": (last - reference) / abs(reference) * 100 if reference else None,
                "dates": [day.isoformat() for day in series["date"]],
                "values": series[column].to_list(),
            }
        )
    return {
        "metrics": metrics,
        "targets": [metric for metric in metrics if metric["points"] >= MIN_TARGET_POINTS],
        "history_days": (frame["date"].max() - frame["date"].min()).days + 1,
        "raw_columns": frame.columns[1:],
        "raw_rows": frame.tail(RAW_ROWS_SHOWN).reverse().rows(),
        "raw_total": len(frame),
    }


def _events_context(uuid: str, data: ArtistData) -> dict:
    today = date.today()
    return {
        "uuid": uuid,
        "upcoming": [event for event in data.events if event.date > today],
        "previous": [event for event in reversed(data.events) if event.date <= today],
        "event_labels": EVENT_LABELS,
        "tomorrow": today + timedelta(days=1),
    }


def _events_partial(request: Request, uuid: str, cache: CacheDep, error: str | None = None) -> HTMLResponse:
    return templates.TemplateResponse(
        request, "partials/events.html", {**_events_context(uuid, cache.read(uuid)), "event_error": error}
    )


@router.post("/{uuid}/events", response_class=HTMLResponse)
def add_event(
    request: Request,
    uuid: ArtistUuid,
    cache: CacheDep,
    storage: StorageDep,
    day: Annotated[date, Form()],
    kind: Annotated[EventKind, Form()],
    label: Annotated[str, Form(max_length=200)] = "",
):
    """Add a release, a concert or a promotion, past or planned."""
    event = Event(date=day, kind=kind, label=label.strip())
    events = storage.load_user_events(uuid)
    if event in events:
        return _events_partial(request, uuid, cache, "Cet événement existe déjà.")
    storage.save_user_events(uuid, [*events, event])
    return _events_partial(request, uuid, cache)


@router.post("/{uuid}/events/delete", response_class=HTMLResponse)
def delete_event(
    request: Request,
    uuid: ArtistUuid,
    cache: CacheDep,
    storage: StorageDep,
    day: Annotated[date, Form()],
    kind: Annotated[EventKind, Form()],
    label: Annotated[str, Form()] = "",
):
    """Remove an event entered by the user."""
    removed = Event(date=day, kind=kind, label=label)
    storage.save_user_events(uuid, [event for event in storage.load_user_events(uuid) if event != removed])
    return _events_partial(request, uuid, cache)


def _options(
    data: ArtistData, context: str, covariates: list[str] | None,
    use_events: bool, custom_file: UploadFile | None,
) -> dict:
    """Read the options shared by the forecast and the backtest."""
    custom = None
    if custom_file is not None and custom_file.filename:
        content = custom_file.file.read(MAX_CSV_BYTES + 1)
        if len(content) > MAX_CSV_BYTES:
            raise ValueError("Le CSV dépasse 2 Mo")
        custom = parse_custom_covariates(content)
    return {
        "context_days": _days(context),
        "past_covariates": covariates or [],
        "events": data.events if use_events else [],
        "custom": custom,
    }


@router.post("/{uuid}/forecast", response_class=HTMLResponse)
def generate_forecast(
    request: Request,
    uuid: ArtistUuid,
    cache: CacheDep,
    target: Annotated[str, Form()],
    model: Annotated[str, Form()] = DEFAULT_MODEL,
    horizon: Annotated[int, Form(ge=1, le=MAX_HORIZON)] = 90,
    context: Annotated[str, Form()] = "max",
    covariates: Annotated[list[str] | None, Form()] = None,
    use_events: Annotated[bool, Form()] = False,
    custom_file: Annotated[UploadFile | None, File()] = None,
):
    """Generate forecast from the cached data (HTMX partial)."""
    try:
        data = cache.read(uuid)
        options = _options(data, context, covariates, use_events, custom_file)
        inputs = build_inputs(data.frame, target, horizon, **options)
        result = run_forecast(model, inputs)
    except ValueError as e:
        return _error(request, str(e))

    history = data.frame.select("date", target).drop_nulls()
    forecast = result.forecast
    last_value, final = history[target][-1], forecast.row(-1, named=True)
    return templates.TemplateResponse(
        request,
        "partials/forecast_result.html",
        {
            "result": result,
            "inputs": inputs,
            "target_label": metric_label(target),
            "last_value": last_value,
            "final": final,
            "change": (final["median"] - last_value) / abs(last_value) * 100 if last_value else None,
            "observed": int(inputs.observed[""].sum()),
            "context_map": context_map(inputs),
            "chart": {
                "context_start": inputs.start.isoformat(),
                "origin": inputs.origin.isoformat(),
                "horizon": horizon,
                "history": {"dates": [day.isoformat() for day in history["date"]], "values": history[target].to_list()},
                "forecast": {"dates": [day.isoformat() for day in forecast["date"]]}
                | {name: forecast[name].to_list() for name in forecast.columns[1:]},
                "baseline": result.baseline.tolist() if result.baseline is not None else None,
                "events": [
                    {"date": event.date.isoformat(), "label": f"{EVENT_LABELS[event.kind]} : {event.label or 'sans titre'}"}
                    for event in options["events"]
                    if inputs.start <= event.date <= inputs.dates[-1]
                ],
            },
        },
    )


def context_map(inputs: ForecastInputs, bins: int = 160) -> list[dict]:
    """What the model reads, row by row and period by period, for the coverage view.

    Each cell holds the share of its days that were observed; for the calendar rows, whether
    an event falls in it. Widths are in percent of the context and the horizon together.
    """
    total = inputs.length + inputs.horizon
    edges = np.unique(np.linspace(0, total, min(bins, total) + 1).round().astype(int))
    rows = [("Cible", "target", inputs.target)]
    rows += [(name, "past", row) for name, row in inputs.past.items()]
    rows += [(name, "known", row) for name, row in inputs.known.items()]

    result = []
    for name, role, row in rows:
        calendar = role == "known" and set(np.unique(row)) <= {0.0, 1.0}
        shown = (row == 1.0) if calendar else inputs.observed.get("" if role == "target" else name, np.isfinite(row))
        cells = []
        for left, right in zip(edges[:-1], edges[1:], strict=True):
            days = shown[left:right]
            share = 0.0 if not len(days) else float(days.any() if calendar else days.mean())
            if share:
                cells.append(
                    {"x": left / total * 100, "width": (right - left) / total * 100, "opacity": 0.35 + 0.65 * share}
                )
        result.append({"name": name, "role": role, "calendar": calendar, "days": int(shown.sum()), "cells": cells})
    return result


@router.post("/{uuid}/backtest", response_class=HTMLResponse)
def backtest(
    request: Request,
    uuid: ArtistUuid,
    cache: CacheDep,
    target: Annotated[str, Form()],
    model: Annotated[str, Form()] = DEFAULT_MODEL,
    horizon: Annotated[int, Form(ge=1, le=MAX_HORIZON)] = 90,
    context: Annotated[str, Form()] = "max",
    covariates: Annotated[list[str] | None, Form()] = None,
    use_events: Annotated[bool, Form()] = False,
    custom_file: Annotated[UploadFile | None, File()] = None,
):
    """Replay past periods with and without the long context and the covariates (HTMX partial)."""
    try:
        data = cache.read(uuid)
        if target not in data.frame.columns:
            raise ValueError(f"Aucune donnée pour « {metric_label(target)} »")
        options = _options(data, context, covariates, use_events, custom_file)
        result = run_backtest(model, data.frame, target, horizon, **options)
    except ValueError as e:
        return _error(request, str(e))
    return templates.TemplateResponse(
        request, "partials/backtest_result.html", {"result": result, "target_label": metric_label(target)}
    )


@router.get("/{uuid}/export-csv")
def export_csv(uuid: ArtistUuid, cache: CacheDep, _: CredentialsDep, lookback: Annotated[str, Query()] = "max"):
    """Export the cached data as CSV."""
    try:
        frame = cache.read(uuid, _days(lookback)).frame
    except ValueError:
        frame = cache.read(uuid).frame
    return Response(
        frame.write_csv(),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=artist_{uuid}_data.csv"},
    )
