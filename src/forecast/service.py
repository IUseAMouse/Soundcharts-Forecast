"""Forecasts and backtests, from the prepared inputs to what the interface shows."""

from dataclasses import dataclass
from datetime import date, timedelta
from time import perf_counter

import numpy as np
import polars as pl

from src.forecast.features import ForecastInputs, build_inputs
from src.forecast.models import QUANTILE_NAMES, QUANTILES, ModelSpec, get_spec, use_model

SHORT_CONTEXTS = {90: "Les 90 derniers jours", 365: "La dernière année"}
RECENT_DAYS = 90
BACKTEST_MAX_HORIZON = 90
BACKTEST_ORIGINS = 3


@dataclass
class ForecastResult:
    spec: ModelSpec
    inputs: ForecastInputs  # what the model actually read
    forecast: pl.DataFrame  # date, q10, q25, median, q75, q90
    baseline: np.ndarray | None  # median without covariates, when there are some
    seconds: float


@dataclass
class BacktestRow:
    label: str
    error: float  # mean absolute error of the median, over the mean of the metric
    pinball: float  # same scale, over the whole distribution
    coverage: float | None  # share of the observed days inside the 80% interval
    periods: int


@dataclass
class BacktestResult:
    spec: ModelSpec
    horizon: int
    origins: list[date]
    rows: list[BacktestRow]
    seconds: float

    @property
    def best(self) -> BacktestRow:
        return min(self.rows, key=lambda row: row.pinball)


def run_forecast(model_key: str, inputs: ForecastInputs) -> ForecastResult:
    """Forecast, and forecast again without covariates so that their effect can be seen."""
    limit = get_spec(model_key).max_context
    if limit is not None and inputs.length > limit:
        raise ValueError(f"Le contexte dépasse les {limit} jours lus par ce modèle.")
    with use_model(model_key) as model:
        started = perf_counter()
        quantiles = model.predict(**inputs.arguments())
        baseline = None
        if inputs.past or inputs.known:
            baseline = model.predict(**inputs.target_only().arguments())[:, QUANTILES.index(0.5)]
        seconds = perf_counter() - started
    forecast = pl.DataFrame(
        {"date": inputs.dates[inputs.length :]}
        | {name: quantiles[:, i] for i, name in enumerate(QUANTILE_NAMES)}
    )
    return ForecastResult(model.spec, inputs, forecast, baseline, seconds)


def _score(quantiles: np.ndarray, actual: np.ndarray) -> tuple[float, float, float]:
    """(relative error, relative pinball loss, coverage) on the days that were observed."""
    seen = np.isfinite(actual)
    actual, quantiles = actual[seen], quantiles[seen]
    scale = max(float(np.mean(np.abs(actual))), 1e-9)
    levels = np.array(QUANTILES)
    gap = actual[:, None] - quantiles
    pinball = 2 * np.mean(np.maximum(levels * gap, (levels - 1) * gap)) / scale
    error = np.mean(np.abs(actual - quantiles[:, QUANTILES.index(0.5)])) / scale
    inside = np.mean((actual >= quantiles[:, 0]) & (actual <= quantiles[:, -1]))
    return float(error), float(pinball), float(inside)


def run_backtest(
    model_key: str,
    frame: pl.DataFrame,
    target: str,
    horizon: int,
    max_origins: int = BACKTEST_ORIGINS,
    **options,
) -> BacktestResult:
    """Replay past periods, to measure what the long context and the covariates bring.

    Each period is forecast from the data available before it, then compared with what
    happened. The events are given as known in advance, which release dates are.

    Args:
        options: `context_days`, `past_covariates`, `events` and `custom` of `build_inputs`
    """
    horizon = min(horizon, BACKTEST_MAX_HORIZON)
    observed = frame.select("date", target).drop_nulls().sort("date")
    if observed.is_empty():
        raise ValueError("Aucune donnée à rejouer.")
    truth = dict(observed.iter_rows())
    last = observed["date"].max()

    scores: dict[str, list[tuple[float, float, float]]] = {}
    origins = []
    started = perf_counter()
    with use_model(model_key) as model:
        for k in range(1, max_origins + 1):
            try:
                inputs = build_inputs(
                    frame, target, horizon, origin=last - timedelta(days=horizon * k), **options
                )
            except ValueError:
                break  # not enough history left before this period
            actual = np.array([truth.get(day, np.nan) for day in inputs.dates[inputs.length :]], dtype=float)
            if np.isfinite(actual).sum() < 5 or inputs.observed[""][-RECENT_DAYS:].sum() < 5:
                continue
            origins.append(inputs.origin)

            variants = {
                label: inputs.target_only(days)
                for days, label in SHORT_CONTEXTS.items()
                if inputs.length > days
            }
            variants["Tout le contexte"] = inputs.target_only()
            if inputs.past or inputs.known:
                variants["Tout le contexte + covariables"] = inputs

            naive = np.full((horizon, len(QUANTILES)), inputs.target[-1])
            scores.setdefault("Repère : la valeur ne bouge plus", []).append(_score(naive, actual))
            for label, variant in variants.items():
                scores.setdefault(label, []).append(_score(model.predict(**variant.arguments()), actual))
        spec = model.spec
    if not origins:
        raise ValueError(
            f"Pas assez d'historique pour rejouer une période de {horizon} jours. Essayez un horizon plus court."
        )

    rows = []
    for label, values in scores.items():
        error, pinball, coverage = np.mean(values, axis=0)
        rows.append(BacktestRow(label, error, pinball, None if "Repère" in label else coverage, len(values)))
    return BacktestResult(spec, horizon, origins, rows, perf_counter() - started)
