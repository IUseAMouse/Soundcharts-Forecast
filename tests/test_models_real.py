"""Checks on the real weights and the real API. Not run by default:

    uv run pytest -m models        # downloads up to 4 GB on the first run
    COSHCO_LIVE=1 uv run pytest -m live   # spends about 25 Soundcharts calls
"""

import os

import numpy as np
import pytest

from src.api.client import SoundchartsClient
from src.data.cache import ArtistDataCache
from src.data.storage import CredentialsManager
from src.forecast.models import list_models, use_model

L, H = 400, 30


@pytest.mark.models
@pytest.mark.parametrize("key", [spec.key for spec in list_models()])
def test_model_reads_its_covariates(key):
    """The metric is a noisy copy of a random driver, so only a model that really reads the
    driver over the horizon can forecast it."""
    rng = np.random.default_rng(1)
    driver = np.convolve(rng.normal(size=L + H + 4), np.ones(5) / 5, "valid") * 3
    series = 500 + 60 * driver + rng.normal(0, 4, L + H)
    target = series[:L].copy()
    target[50:60] = np.nan

    with use_model(key) as model:
        def error(**covariates):
            return np.abs(model.predict(target, H, **covariates)[:, 2] - series[L:]).mean()

        alone = error()
        assert error(known=driver[None]) < alone / 3
        # Its past alone says nothing of the future: a better score would be a leak.
        assert error(past=driver[None, :L]) > alone / 2


@pytest.mark.live
@pytest.mark.skipif(not os.environ.get("COSHCO_LIVE"), reason="set COSHCO_LIVE=1 to spend API calls")
def test_real_api(storage):
    credentials = CredentialsManager().load_credentials()
    assert credentials, "no credentials in .env"
    with SoundchartsClient(*credentials) as client:
        artist = client.search_artist("Tizzy Miller")[0]
        data = ArtistDataCache(client, storage).load(artist.uuid, lookback_days=400)
    assert data.warnings == []
    assert data.events
    assert data.frame["spotify_listeners"].count() > 100  # more than one page
