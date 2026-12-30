"""Shared fixtures. No test here reads the real `.env`, the real cache or the network."""

import os
import re
from datetime import date, timedelta

import httpx
import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from src import dependencies
from src.api.client import SoundchartsClient
from src.data.storage import CredentialsManager, DataStorage
from src.forecast import models
from src.forecast.models import QUANTILES, ForecastModel
from src.main import app

UUID = "11111111-2222-3333-4444-555555555555"


class FakeSoundcharts:
    """An in-memory Soundcharts API with the behaviour of the real one: 100 rows per page at most."""

    def __init__(self):
        self.today = date.today()
        self.requests: list[httpx.Request] = []
        self.failures: dict[str, int] = {}  # part of a path -> status code
        self.valid_key = "good-key"
        self.series: dict[str, list[dict]] = {}
        self.albums: list[dict] = []
        self.events: list[dict] = []
        self.fill(days=400)

    def fill(self, days: int) -> None:
        dates = [self.today - timedelta(days=days - 1 - i) for i in range(days)]
        stamp = "{}T00:00:00+00:00".format
        self.series = {
            "streaming/spotify/listening": [
                {"date": stamp(d), "value": 1000 + 10 * i} for i, d in enumerate(dates)
            ],
            "audience/spotify": [{"date": stamp(d), "followerCount": 50 + i} for i, d in enumerate(dates)],
            "audience/instagram": [
                {"date": stamp(d), "followerCount": 300 + i, "postCount": 5, "likeCount": None}
                for i, d in enumerate(dates)
                if i % 3 == 0
            ],
        }
        self.albums = [
            {"name": "Premier", "type": "single", "releaseDate": stamp(self.today - timedelta(days=days // 2))},
            {"name": "Best of", "type": "compil", "releaseDate": stamp(self.today - timedelta(days=days // 3))},
        ]

    def paths(self) -> list[str]:
        return [request.url.path for request in self.requests]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path, params = request.url.path, request.url.params
        for part, status in self.failures.items():
            if part in path:
                return httpx.Response(status, json={"errors": [{"message": "panne simulée", "code": status}]})
        if request.headers.get("x-api-key") != self.valid_key:
            return httpx.Response(403, json={"errors": [{"message": "Forbidden"}]})
        artist = {"uuid": UUID, "slug": "tizzy", "name": "Tizzy <Test>", "appUrl": "https://example.com"}
        if "/artist/search/" in path:
            return httpx.Response(200, json={"items": [artist]})
        if re.fullmatch(rf"/api/v2/artist/{UUID}", path):
            return httpx.Response(200, json={"object": artist})
        if path.endswith("/albums"):
            rows = self.albums
        elif path.endswith("/events"):
            rows = self.events
        else:
            rows = next((r for name, r in self.series.items() if path.endswith(name)), None)
            if rows is None:
                return httpx.Response(404, json={"errors": [{"message": "Not found"}]})
            rows = [r for r in rows if params["startDate"] <= r["date"][:10] <= params["endDate"]]
        offset, limit = int(params.get("offset", 0)), int(params.get("limit", 100))
        assert limit <= 100, "the real API refuses more than 100 rows"
        page = {"offset": offset, "limit": limit, "total": len(rows)}
        return httpx.Response(
            200, json={"items": rows[offset : offset + limit], "page": page}, headers={"x-quota-remaining": "123"}
        )


class FakeModel(ForecastModel):
    """Repeats the last value, and adds 100 on the days when a known covariate is on."""

    calls: list[dict] = []

    def _predict(self, target, past, known, horizon, start):
        type(self).calls.append(
            {"target": target, "past": past, "known": known, "horizon": horizon, "start": start}
        )
        level = target[np.isfinite(target)][-1]
        bump = 100 * known[:, -horizon:].max(axis=0) if len(known) else np.zeros(horizon)
        return level + bump[:, None] + (np.array(QUANTILES) - 0.5) * 20


@pytest.fixture
def api() -> FakeSoundcharts:
    return FakeSoundcharts()


@pytest.fixture(autouse=True)
def isolation(monkeypatch, api):
    """Send every HTTP call to the fake API, and forget sessions and loaded models."""
    original = SoundchartsClient.__init__

    def init(self, app_id, api_key, transport=None):
        original(self, app_id, api_key, transport or httpx.MockTransport(api))

    if not os.environ.get("COSHCO_LIVE"):
        monkeypatch.setattr(SoundchartsClient, "__init__", init)
    monkeypatch.setattr("src.api.client.time.sleep", lambda seconds: None)
    monkeypatch.setattr(dependencies, "_sessions", {})


@pytest.fixture
def storage(tmp_path) -> DataStorage:
    return DataStorage(tmp_path / "data")


@pytest.fixture
def credentials(tmp_path) -> CredentialsManager:
    return CredentialsManager(tmp_path / ".env")


@pytest.fixture
def fake_model(monkeypatch) -> type[FakeModel]:
    """Replace every model with FakeModel."""
    registry = {key: (spec, FakeModel) for key, (spec, _) in models._REGISTRY.items()}
    monkeypatch.setattr(models, "_REGISTRY", registry)
    monkeypatch.setattr(models, "_loaded", None)
    monkeypatch.setattr(FakeModel, "calls", [])
    return FakeModel


@pytest.fixture
def web(storage, credentials):
    """A browser that is not logged in."""
    app.dependency_overrides[dependencies.get_storage] = lambda: storage
    app.dependency_overrides[dependencies.get_credentials_manager] = lambda: credentials
    with TestClient(app, raise_server_exceptions=False, follow_redirects=False) as client:
        yield client
    app.dependency_overrides.clear()


@pytest.fixture
def logged(web):
    """A browser that is logged in."""
    assert web.post("/auth/login", data={"app_id": "app", "api_key": "good-key"}).status_code == 302
    return web


@pytest.fixture
def frame() -> pl.DataFrame:
    """300 consecutive days of a target, a sparse covariate, a constant one and a short one."""
    n, start = 300, date(2026, 1, 1)
    return pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(n)],
            "spotify_listeners": [1000.0 + i for i in range(n)],
            "instagram_followers": [float(i) if i % 7 == 0 else None for i in range(n)],
            "instagram_posts": [5.0] * n,
            "tiktok_followers": [None] * (n - 3) + [1.0, 2.0, 3.0],
        }
    )
