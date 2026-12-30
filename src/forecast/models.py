"""Registry of the zero-shot forecasting models, behind one common interface.

Every adapter receives the same arrays and returns the same quantiles, so the rest of
the app never needs to know which library is running:

    target  [L]         history of the metric, NaN where nothing was observed
    past    [P, L]      covariates observed up to the forecast origin
    known   [K, L + H]  covariates known over the history *and* the horizon
    ->      [H, len(QUANTILES)]
"""

import gc
import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date

import numpy as np

logger = logging.getLogger(__name__)

# ci-proto and TimeSSM-2 are only trained between 0.1 and 0.9. Every model is therefore
# asked for the same 80% interval, rather than extrapolating tails for some of them.
QUANTILES: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)
QUANTILE_NAMES: tuple[str, ...] = ("q10", "q25", "median", "q75", "q90")

MAX_HORIZON = 1024


@dataclass(frozen=True)
class ModelSpec:
    """What the interface shows about a model, and what the pipeline needs to know."""

    key: str
    label: str
    author: str
    repo: str
    parameters: str
    download_mb: int
    max_context: int | None  # steps; None when the authors do not document a limit
    license: str
    note: str


class ForecastModel(ABC):
    """A loaded model."""

    def __init__(self, spec: ModelSpec, device: str):
        self.spec = spec
        self.device = device

    @abstractmethod
    def _predict(
        self, target: np.ndarray, past: np.ndarray, known: np.ndarray, horizon: int, start: date
    ) -> np.ndarray:
        """Return [horizon, len(QUANTILES)]. `past` and `known` may have zero rows."""

    def predict(
        self,
        target: np.ndarray,
        horizon: int,
        past: np.ndarray | None = None,
        known: np.ndarray | None = None,
        start: date = date(2020, 1, 1),
    ) -> np.ndarray:
        """Validate the inputs, run the model and check what it returns."""
        target = np.asarray(target, dtype=np.float32)
        length = target.shape[-1]
        past = np.empty((0, length), np.float32) if past is None else np.asarray(past, np.float32)
        known = np.empty((0, length + horizon), np.float32) if known is None else np.asarray(known, np.float32)

        if target.ndim != 1:
            raise ValueError(f"target must be one-dimensional, got shape {target.shape}")
        if not 1 <= horizon <= MAX_HORIZON:
            raise ValueError(f"horizon must be between 1 and {MAX_HORIZON}, got {horizon}")
        if past.ndim != 2 or past.shape[1] != length:
            raise ValueError(f"past covariates must be [P, {length}], got {past.shape}")
        if known.ndim != 2 or known.shape[1] != length + horizon:
            raise ValueError(f"known covariates must be [K, {length + horizon}], got {known.shape}")

        limit = self.spec.max_context
        if limit is not None and length > limit:
            target, past, known = target[-limit:], past[:, -limit:], known[:, -(limit + horizon):]

        quantiles = np.asarray(self._predict(target, past, known, horizon, start), dtype=np.float64)
        if quantiles.shape != (horizon, len(QUANTILES)):
            raise RuntimeError(f"{self.spec.label} returned shape {quantiles.shape}")
        if not np.isfinite(quantiles).all():
            raise RuntimeError(f"{self.spec.label} returned non-finite values")
        return np.sort(quantiles, axis=1)


class Chronos3(ForecastModel):
    def __init__(self, spec: ModelSpec, device: str):
        super().__init__(spec, device)
        import torch
        from chronos import Chronos3Pipeline

        # The weights are stored in float16, which CPUs run slowly or not at all.
        dtype = torch.float32 if device == "cpu" else torch.float16
        self._pipeline = Chronos3Pipeline.from_pretrained(spec.repo, device_map=device, dtype=dtype)

    def _predict(self, target, past, known, horizon, start):
        length = len(target)
        item: dict = {"target": target}
        history = {f"past_{i}": row for i, row in enumerate(past)}
        history |= {f"known_{i}": row[:length] for i, row in enumerate(known)}
        if history:
            item["past_covariates"] = history
        if len(known):
            item["future_covariates"] = {f"known_{i}": row[length:] for i, row in enumerate(known)}
        # Same setting as the library's own `predict_df` for daily data.
        quantiles, _ = self._pipeline.predict_quantiles(
            [item], prediction_length=horizon, quantile_levels=list(QUANTILES), trend_differencing=True
        )
        return quantiles[0][0].float().cpu().numpy()


class CiProto(ForecastModel):
    def __init__(self, spec: ModelSpec, device: str):
        super().__init__(spec, device)
        from pathlib import Path

        import continuousintelligence as ci
        from huggingface_hub import hf_hub_download

        # `load_model(repo)` would also fetch model-long.ckpt (670 MB), which only serves
        # histories above 16,384 steps: 45 years of daily data.
        files = [hf_hub_download(spec.repo, name) for name in ("config.json", "tta.json", "model.ckpt")]
        # Its bfloat16 default is emulated on most CPUs: float32 there is over 20x faster.
        overrides = {"bfloat16": False} if device == "cpu" else None
        self._model = ci.load_model(Path(files[-1]).parent, device=device, tta_overrides=overrides)

    def _predict(self, target, past, known, horizon, start):
        import torch

        first_day = np.datetime64(start, "ns").astype(np.int64)
        day = np.timedelta64(1, "D").astype("timedelta64[ns]").astype(np.int64)
        stamps = first_day + day * np.arange(len(target) + horizon, dtype=np.int64)
        forecast = self._model.forecast(
            target[None],
            horizon=horizon,
            past_covariates=past if len(past) else None,
            future_covariates=known if len(known) else None,
            timestamps=torch.from_numpy(stamps),
            freq="D",
        )[0]  # [Q, H], levels 0.1 to 0.9
        levels = self._model.quantiles.cpu().numpy()
        return np.stack([np.interp(QUANTILES, levels, step) for step in np.sort(forecast.T, axis=1)])


class TimeSSM2(ForecastModel):
    def __init__(self, spec: ModelSpec, device: str):
        super().__init__(spec, device)
        import timessm

        self._timessm = timessm
        self._model = timessm.from_pretrained(spec.repo, device=device)

    def _predict(self, target, past, known, horizon, start):
        return self._timessm.forecast(
            self._model,
            target,
            horizon,
            freq="D",
            past_covariates=list(past) or None,
            future_covariates=list(known) or None,
            quantile_levels=QUANTILES,
        )[0]


class T0Gamma(ForecastModel):
    def __init__(self, spec: ModelSpec, device: str):
        super().__init__(spec, device)
        from t0 import T0Forecaster

        self._model = T0Forecaster.from_pretrained(spec.repo).eval().to(device)

    def _predict(self, target, past, known, horizon, start):
        forecast = self._model.predict(
            np.concatenate([target[None], past])[None],  # [1, 1 + P, L]; the target is row 0
            horizon=horizon,
            quantile_levels=QUANTILES,
            future_covariates=known[None] if len(known) else None,
            # The four adjustments its authors recommend enabling.
            trim_leading_missing=True,
            symmetric_averaging=True,
            clip_nonnegative=True,
            snap_integers=True,
        )
        return forecast.quantiles[0, 0].float().cpu().numpy()


class Timestral(ForecastModel):
    def __init__(self, spec: ModelSpec, device: str):
        super().__init__(spec, device)
        from timestral import TimestralForecaster

        self._model = TimestralForecaster.from_pretrained(spec.repo, device=device)

    def _predict(self, target, past, known, horizon, start):
        forecast = self._model.forecast(
            target[None, None],
            prediction_length=horizon,
            past_covariates=past[None] if len(past) else None,
            known_covariates=known[None] if len(known) else None,
        )
        return np.stack([forecast.quantile(level)[0, 0].cpu().numpy() for level in QUANTILES], axis=1)


_REGISTRY: dict[str, tuple[ModelSpec, type[ForecastModel]]] = {
    spec.key: (spec, adapter)
    for spec, adapter in (
        (
            ModelSpec(
                "chronos-3", "Chronos-3 Small", "Amazon", "amazon/chronos-3-small", "156M", 311, 32_768,
                "Apache-2.0", "Le successeur de Chronos-2, dans la taille conseillée sur processeur.",
            ),
            Chronos3,
        ),
        (
            ModelSpec(
                "chronos-3-base", "Chronos-3 Base", "Amazon", "amazon/chronos-3-base", "473M", 947, 32_768,
                "Apache-2.0", "Plus précis que Small, plus lent sans carte graphique.",
            ),
            Chronos3,
        ),
        (
            ModelSpec(
                "ci-proto", "ci-proto", "Continuous Intelligence", "ContinuousIntelligence/ci-proto", "167M", 669,
                16_384, "ci-proto Licence (usage interne libre)", "Modèle récurrent (Mamba-3), pensé pour les longs historiques.",
            ),
            CiProto,
        ),
        (
            ModelSpec(
                "timessm-2", "TimeSSM-2", "Yvann Vincent", "IUseAMouse/TimeSSM-2", "9,6M", 39, 32_768,
                "Apache-2.0", "Le plus léger : un modèle à espace d'états qui lit la série avec ses covariables.",
            ),
            TimeSSM2,
        ),
        (
            ModelSpec(
                "t0-gamma", "t0-gamma", "The Forecasting Company", "theforecastingcompany/t0-gamma", "256M", 1022,
                None, "Apache-2.0", "Conçu pour les covariables connues à l'avance.",
            ),
            T0Gamma,
        ),
        (
            ModelSpec(
                "timestral-209m", "Timestral-209M", "Mistral AI", "mistralai/Timestral-209M", "209M", 837, 32_768,
                "MIT modifiée (sociétés < 20 M$ de revenu mensuel)", "Le plus grand modèle de la famille Timestral.",
            ),
            Timestral,
        ),
    )
}

DEFAULT_MODEL = "chronos-3"

# One model in memory at a time: together they need more RAM than a laptop has. The lock
# also keeps two requests from running (or evicting) the same model concurrently.
_lock = threading.RLock()
_loaded: ForecastModel | None = None


def list_models() -> list[ModelSpec]:
    return [spec for spec, _ in _REGISTRY.values()]


def get_spec(key: str) -> ModelSpec:
    if key not in _REGISTRY:
        raise ValueError(f"Modèle inconnu : {key}")
    return _REGISTRY[key][0]


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class use_model:
    """Context manager giving exclusive access to a model, loading it if needed."""

    def __init__(self, key: str):
        get_spec(key)
        self._key = key

    def __enter__(self) -> ForecastModel:
        global _loaded
        _lock.acquire()
        try:
            if _loaded is None or _loaded.spec.key != self._key:
                _loaded = None
                gc.collect()
                spec, adapter = _REGISTRY[self._key]
                logger.info("Loading %s", spec.repo)
                _loaded = adapter(spec, _device())
            return _loaded
        except BaseException:
            _lock.release()
            raise

    def __exit__(self, *exc) -> None:
        _lock.release()
