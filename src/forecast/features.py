"""Turns an artist's data into the arrays the models read."""

import io
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import polars as pl

from src.data.events import EVENT_LABELS, Event
from src.data.sources import metric_label

MIN_TARGET_POINTS = 30
MIN_COVARIATE_POINTS = 10
# Spotify counts monthly listeners over 28 rolling days, so a release weighs on the metric
# for that long: the models get this window in addition to the day itself.
RELEASE_WINDOW_DAYS = 28


@dataclass
class ForecastInputs:
    """Daily arrays ending at the forecast origin, plus what is known of the horizon."""

    start: date  # first day of the context
    origin: date  # last day of the context
    horizon: int
    target: np.ndarray  # [L], gaps interpolated
    past: dict[str, np.ndarray] = field(default_factory=dict)  # label -> [L]
    known: dict[str, np.ndarray] = field(default_factory=dict)  # label -> [L + H]
    notes: list[str] = field(default_factory=list)
    observed: dict[str, np.ndarray] = field(default_factory=dict)  # label ("" for the target) -> [L] bool

    @property
    def length(self) -> int:
        return len(self.target)

    @property
    def dates(self) -> list[date]:
        """Every day of the context, then of the horizon."""
        return [self.start + timedelta(days=i) for i in range(self.length + self.horizon)]

    def arguments(self) -> dict:
        """Arguments of `ForecastModel.predict`."""
        return {
            "target": self.target,
            "horizon": self.horizon,
            "past": np.stack(list(self.past.values())) if self.past else None,
            "known": np.stack(list(self.known.values())) if self.known else None,
            "start": self.start,
        }

    def target_only(self, context_days: int | None = None) -> "ForecastInputs":
        """The same forecast without covariates, optionally on a shorter history."""
        length = min(self.length, context_days or self.length)
        return ForecastInputs(
            start=self.origin - timedelta(days=length - 1),
            origin=self.origin,
            horizon=self.horizon,
            target=self.target[-length:],
            observed={"": self.observed[""][-length:]},
        )


def parse_custom_covariates(content: bytes) -> pl.DataFrame:
    """Read a CSV of covariates: a `date` column, then one numeric column per covariate."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp1252", errors="replace")  # Excel on Windows
    header = text.split("\n", 1)[0]
    separator = ";" if ";" in header else ","
    try:
        df = pl.read_csv(io.StringIO(text), separator=separator, infer_schema=False)
    except pl.exceptions.PolarsError as e:
        raise ValueError(f"CSV illisible : {e}") from e
    df = df.rename({column: column.strip() for column in df.columns})

    date_column = next((column for column in df.columns if column.lower() == "date"), None)
    if date_column is None:
        raise ValueError("Le CSV doit contenir une colonne « date »")
    names = [column for column in df.columns if column != date_column and column]
    if not names:
        raise ValueError("Le CSV doit contenir au moins une colonne en plus de « date »")

    raw = pl.col(date_column).str.strip_chars()
    df = df.filter(raw.is_not_null() & (raw != "")).with_columns(
        pl.coalesce(raw.str.to_date("%Y-%m-%d", strict=False), raw.str.to_date("%d/%m/%Y", strict=False)).alias("_day")
    )
    if df.is_empty():
        raise ValueError("Le CSV ne contient aucune ligne")
    if df["_day"].null_count():
        bad = df.filter(pl.col("_day").is_null())[date_column][0]
        raise ValueError(f"Date illisible : « {bad} ». Formats acceptés : 2027-01-31 ou 31/01/2027")
    if df["_day"].n_unique() != len(df):
        raise ValueError("Le CSV contient plusieurs lignes pour la même date")

    columns = []
    for name in names:
        text_values = df[name].str.replace_all(r"[\s\u00a0\u202f]", "").replace("", None)
        if separator == ";":
            text_values = text_values.str.replace(",", ".", literal=True)
        values = text_values.cast(pl.Float64, strict=False)
        if values.null_count() > text_values.null_count() or not values.drop_nulls().is_finite().all():
            raise ValueError(f"La colonne « {name} » contient des valeurs non numériques")
        columns.append(values.alias(name))
    return pl.DataFrame([df["_day"].alias("date"), *columns]).sort("date")


def _on_grid(df: pl.DataFrame, column: str, start: date, length: int) -> np.ndarray:
    """Values of a column on consecutive days, NaN where nothing was observed."""
    values = np.full(length, np.nan)
    observed = df.select("date", pl.col(column).cast(pl.Float64)).drop_nulls()
    for day, value in observed.iter_rows():
        index = (day - start).days
        if 0 <= index < length:
            values[index] = value
    return values


def _fill_gaps(values: np.ndarray) -> np.ndarray:
    """Draw a line across the days that were not measured, without extending either end.

    These metrics are levels that keep existing between two readings. Interpolating beat
    leaving the gaps empty in 43 of the 60 past periods we compared (5 artists, 2 models).
    """
    seen = np.flatnonzero(np.isfinite(values))
    if not len(seen):
        return values
    inner = np.arange(seen[0], seen[-1] + 1)
    filled = values.copy()
    filled[inner] = np.interp(inner, seen, values[seen])
    return filled


def _event_covariates(events: list[Event], start: date, length: int, total: int) -> tuple[dict, list[str]]:
    """One 0/1 row per kind of event, and one for the weeks that follow a release."""
    rows, notes = {}, []
    for kind, label in EVENT_LABELS.items():
        row = np.zeros(total)
        for event in events:
            index = (event.date - start).days
            if event.kind == kind and 0 <= index < total:
                row[index] = 1.0
        if row[:length].any():
            rows[f"Calendrier : {label}"] = row
        elif row.any():
            notes.append(
                f"« {label} » est prévu, mais aucun n'apparaît dans l'historique : sans précédent, "
                "le modèle ne peut pas en estimer l'effet. Il est ignoré."
            )

    window = np.zeros(total)
    for event in events:
        if event.kind in ("single", "album"):
            first = (event.date - start).days
            window[max(0, first) : max(0, first + RELEASE_WINDOW_DAYS)] = 1.0
    if window[:length].any():
        rows[f"{RELEASE_WINDOW_DAYS} jours après une sortie"] = window
    return rows, notes


def build_inputs(
    frame: pl.DataFrame,
    target: str,
    horizon: int,
    context_days: int | None = None,
    past_covariates: list[str] | None = None,
    events: list[Event] | None = None,
    custom: pl.DataFrame | None = None,
    origin: date | None = None,
) -> ForecastInputs:
    """
    Args:
        frame: `date` and one column per metric
        target: Column to forecast
        horizon: Days to forecast
        context_days: Days of history to read, or None for all of them
        past_covariates: Metrics read alongside the target; their future is unknown
        events: Dated events, past and planned
        custom: Covariates of the user, from `parse_custom_covariates`
        origin: Pretend that nothing was observed after this day (to test on the past)
    """
    if target not in frame.columns:
        raise ValueError(f"Aucune donnée pour « {metric_label(target)} »")
    if origin is not None:
        frame = frame.filter(pl.col("date") <= origin)
    observed = frame.select("date", target).drop_nulls()
    if len(observed) < MIN_TARGET_POINTS:
        raise ValueError(
            f"Historique trop court pour « {metric_label(target)} » : "
            f"{len(observed)} points, il en faut au moins {MIN_TARGET_POINTS}."
        )

    first, last = observed["date"].min(), observed["date"].max()
    if context_days is not None:
        first = max(first, last - timedelta(days=context_days - 1))
    length = (last - first).days + 1
    raw = _on_grid(observed, target, first, length)
    inputs = ForecastInputs(
        start=first, origin=last, horizon=horizon, target=_fill_gaps(raw), observed={"": np.isfinite(raw)}
    )
    points = int(inputs.observed[""].sum())
    if points < MIN_TARGET_POINTS:
        raise ValueError(f"Seulement {points} points observés dans ce contexte : choisissez une période plus longue.")

    for column in past_covariates or []:
        if column == target or column not in frame.columns:
            continue
        row = _on_grid(frame, column, first, length)
        values = row[np.isfinite(row)]
        if len(values) < MIN_COVARIATE_POINTS:
            inputs.notes.append(f"{metric_label(column)} : trop peu de points sur la période, ignoré.")
        elif np.ptp(values) == 0:
            inputs.notes.append(f"{metric_label(column)} : constant sur la période, ignoré.")
        else:
            inputs.past[metric_label(column)] = _fill_gaps(row)
            inputs.observed[metric_label(column)] = np.isfinite(row)

    total = length + horizon
    if events:
        inputs.known, notes = _event_covariates(events, first, length, total)
        inputs.notes += notes

    for column in custom.columns[1:] if custom is not None else []:
        row = _on_grid(custom, column, first, total)
        history, future = np.isfinite(row[:length]), np.isfinite(row[length:])
        name = f"CSV : {column}"
        if history.sum() < MIN_COVARIATE_POINTS:
            inputs.notes.append(
                f"{name} : moins de {MIN_COVARIATE_POINTS} valeurs dans l'historique, ignoré. "
                "Le modèle a besoin du passé d'une covariable pour comprendre son effet."
            )
        elif future.all():
            inputs.known[name] = row
        else:
            inputs.past[name] = row[:length]
            if future.any():
                inputs.notes.append(
                    f"{name} : {int((~future).sum())} jours manquent sur les {horizon} à prévoir, "
                    "seul son passé est utilisé."
                )
    return inputs
