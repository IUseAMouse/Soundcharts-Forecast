"""Tests for the model interface, the forecasts and the backtests."""

import threading
from datetime import date, timedelta

import numpy as np
import pytest

from src.data.events import Event
from src.forecast import models
from src.forecast.features import build_inputs
from src.forecast.models import QUANTILES, get_spec, list_models, use_model
from src.forecast.service import _score, run_backtest, run_forecast

TARGET = "spotify_listeners"
LAST = date(2026, 1, 1) + timedelta(days=299)


def test_requested_models_are_available():
    keys = {spec.key for spec in list_models()}
    assert {"chronos-3", "ci-proto", "timessm-2", "t0-gamma", "timestral-209m"} <= keys
    assert models.DEFAULT_MODEL in keys
    with pytest.raises(ValueError, match="inconnu"):
        get_spec("chronos-2")


class TestInterface:
    def test_shapes_are_checked(self, fake_model):
        with use_model("chronos-3") as model:
            assert model.predict(np.arange(50.0), 7).shape == (7, len(QUANTILES))
            for bad in ({"past": np.zeros((1, 49))}, {"known": np.zeros((1, 50))}):
                with pytest.raises(ValueError):
                    model.predict(np.arange(50.0), 7, **bad)
            for horizon in (0, 2000):
                with pytest.raises(ValueError):
                    model.predict(np.arange(50.0), horizon)

    def test_context_above_the_limit_is_cut_on_every_row(self, fake_model):
        limit = get_spec("ci-proto").max_context
        with use_model("ci-proto") as model:
            model.predict(np.arange(limit + 5.0), 3, past=np.zeros((1, limit + 5)), known=np.zeros((2, limit + 8)))
        call = fake_model.calls[-1]
        assert call["target"].shape == (limit,) and call["target"][-1] == limit + 4
        assert call["past"].shape == (1, limit) and call["known"].shape == (2, limit + 3)

    def test_non_finite_output_is_refused(self, fake_model, monkeypatch):
        monkeypatch.setattr(fake_model, "_predict", lambda self, *a: np.full((3, len(QUANTILES)), np.nan))
        with use_model("chronos-3") as model, pytest.raises(RuntimeError, match="non-finite"):
            model.predict(np.arange(50.0), 3)

    def test_a_single_model_stays_in_memory(self, fake_model):
        with use_model("chronos-3") as first:
            pass
        with use_model("chronos-3") as again:
            assert again is first
        with use_model("t0-gamma") as other:
            assert models._loaded is other

    def test_a_failed_load_does_not_block_the_next_one(self, fake_model, monkeypatch):
        """A lock kept after an error would freeze every later forecast."""
        broken = dict(models._REGISTRY)

        def fail(spec, device):
            raise OSError("download interrupted")

        broken["t0-gamma"] = (broken["t0-gamma"][0], fail)
        monkeypatch.setattr(models, "_REGISTRY", broken)
        with pytest.raises(OSError):
            with use_model("t0-gamma"):
                pass
        done = threading.Event()

        def other_request():
            with use_model("chronos-3"):
                done.set()

        threading.Thread(target=other_request, daemon=True).start()
        assert done.wait(5)


class TestForecast:
    def test_univariate(self, fake_model, frame):
        result = run_forecast("chronos-3", build_inputs(frame, TARGET, 30))
        assert result.baseline is None and len(fake_model.calls) == 1
        assert result.forecast["date"][0] == LAST + timedelta(days=1) and len(result.forecast) == 30
        bands = result.forecast.select("q10", "q25", "median", "q75", "q90").to_numpy()
        assert (np.diff(bands, axis=1) >= 0).all()

    def test_future_covariates_change_the_forecast(self, fake_model, frame):
        events = [Event(date=LAST - timedelta(days=60), kind="single"), Event(date=LAST + timedelta(days=5), kind="single")]
        result = run_forecast("chronos-3", build_inputs(frame, TARGET, 40, events=events))
        effect = result.forecast["median"].to_numpy() - result.baseline
        assert np.flatnonzero(effect).tolist() == list(range(4, 32))  # the 28 days after the release


class TestBacktest:
    def test_variants_and_periods(self, fake_model, frame):
        result = run_backtest("chronos-3", frame, TARGET, 30, past_covariates=["instagram_followers"])
        assert result.origins == [LAST - timedelta(days=30 * k) for k in (1, 2, 3)]
        assert [row.label for row in result.rows] == [
            "Repère : la valeur ne bouge plus", "Les 90 derniers jours", "Tout le contexte", "Tout le contexte + covariables",
        ]
        assert result.best in result.rows
        for call in fake_model.calls:  # nothing after the origin may reach the model
            last_day = call["start"] + timedelta(days=len(call["target"]) - 1)
            assert last_day in result.origins
            assert np.nanmax(call["target"]) == 1000 + (last_day - date(2026, 1, 1)).days

    def test_long_horizons_are_capped(self, fake_model, frame):
        assert run_backtest("chronos-3", frame, TARGET, 365).horizon == 90

    def test_without_enough_history(self, fake_model, frame):
        with pytest.raises(ValueError, match="Pas assez"):
            run_backtest("chronos-3", frame.head(60), TARGET, 90)

    def test_score(self):
        actual = np.array([10.0, np.nan, 30.0])
        perfect = np.repeat(np.array([[10.0], [0.0], [30.0]]), len(QUANTILES), axis=1)
        assert _score(perfect, actual) == (0, 0, 1)
        error, pinball, coverage = _score(perfect + 5, actual)
        assert error == pytest.approx(0.25) and coverage == 0
        assert pinball == pytest.approx(0.25)  # symmetric levels, constant miss
