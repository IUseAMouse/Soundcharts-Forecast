"""Tests for the pages, through HTTP."""

import base64
import re
import threading
import time
from datetime import timedelta

import pytest

from src.data.sources import SOURCES
from tests.conftest import UUID

HTMX = {"HX-Request": "true"}
ARTIST = f"/artist/{UUID}"
ALL_SOURCES = {"sources": list(SOURCES)}


@pytest.fixture
def loaded(logged):
    response = logged.post(f"{ARTIST}/load-data", data=ALL_SOURCES, headers=HTMX)
    assert response.status_code == 200, response.text
    return logged


class TestSession:
    def test_login_page_renders(self, web):
        """Regression: every page answered 500 with the current Starlette."""
        assert web.get("/auth/login").status_code == 200

    def test_pages_send_visitors_to_the_login(self, web):
        for path in ("/", "/search/", ARTIST, "/api/storage-stats", f"{ARTIST}/export-csv"):
            response = web.get(path)
            assert response.status_code == 302 and response.headers["location"] == "/auth/login", path

    def test_an_expired_session_redirects_htmx(self, web):
        """HTMX ignores a plain 401: the button seemed to do nothing."""
        response = web.post(f"{ARTIST}/forecast", data={"target": "x"}, headers=HTMX)
        assert response.status_code == 401 and response.headers["HX-Redirect"] == "/auth/login"

    def test_cache_cannot_be_deleted_by_visitors(self, web):
        assert web.delete("/api/cache").status_code == 302

    def test_the_cookie_does_not_contain_the_key(self, logged):
        value = logged.cookies["session"].split(".")[0]
        assert b"good-key" not in base64.b64decode(value + "=" * (-len(value) % 4))

    def test_wrong_credentials(self, web):
        response = web.post("/auth/login", data={"app_id": "a", "api_key": "bad"})
        assert response.status_code == 400 and "refusés" in response.text
        assert web.get("/search/").status_code == 302

    def test_refused_saved_credentials_are_not_erased(self, web, credentials):
        """Regression: a single refusal deleted the whole .env file."""
        credentials.save_credentials("app", "bad-key")
        web.post("/auth/login-existing")
        assert "Forbidden" in web.get("/search/results", params={"q": "tizzy"}, headers=HTMX).text
        assert credentials.load_credentials() == ("app", "bad-key")

    def test_saved_credentials(self, web, credentials):
        web.post("/auth/login", data={"app_id": "app", "api_key": "good-key", "save_credentials": "true"})
        web.get("/auth/logout")
        assert web.get("/search/").status_code == 302
        assert web.post("/auth/login-existing").headers["location"] == "/search/"
        assert web.get("/search/").status_code == 200

    def test_an_outage_at_login_is_explained(self, web, api):
        api.failures["/search/"] = 500
        response = web.post("/auth/login", data={"app_id": "a", "api_key": "good-key"})
        assert response.status_code == 400 and "panne simulée" in response.text


class TestPages:
    def test_search(self, logged, api):
        assert logged.get("/search/").status_code == 200
        text = logged.get("/search/results", params={"q": "tizzy"}, headers=HTMX).text
        assert "Tizzy &lt;Test&gt;" in text
        calls = len(api.requests)
        assert logged.get("/search/results", params={"q": "t"}, headers=HTMX).status_code == 200
        assert len(api.requests) == calls  # one letter does not spend the quota

    def test_search_failure_is_shown(self, logged, api):
        api.failures["/search/"] = 500
        assert "panne simulée" in logged.get("/search/results", params={"q": "tizzy"}, headers=HTMX).text

    def test_artist_page_and_cached_list(self, logged):
        assert "Tizzy &lt;Test&gt;" in logged.get(ARTIST).text
        assert "Tizzy &lt;Test&gt;" in logged.get("/search/").text

    def test_unknown_pages(self, logged):
        assert logged.get("/nope").status_code == 404
        assert logged.get("/artist/not-a-uuid").status_code == 422

    def test_unexpected_errors_reach_the_screen(self, logged, monkeypatch):
        def crash(*args, **kwargs):
            raise RuntimeError("secret detail")

        monkeypatch.setattr("src.data.cache.ArtistDataCache.load", crash)
        response = logged.post(f"{ARTIST}/load-data", data=ALL_SOURCES, headers=HTMX)
        assert response.status_code == 500
        assert "RuntimeError" in response.text and "secret detail" not in response.text
        assert "<html" not in response.text  # a fragment, since HTMX inserts it in the page


class TestData:
    def test_load(self, loaded, api):
        response = loaded.post(f"{ARTIST}/load-data", data=ALL_SOURCES, headers=HTMX)
        assert "400 jours d'historique" in response.text.replace("&#39;", "'")
        assert "Auditeurs mensuels Spotify" in response.text

    def test_partial_failure_warns(self, logged, api):
        api.failures["audience/instagram"] = 500
        text = logged.post(f"{ARTIST}/load-data", data=ALL_SOURCES, headers=HTMX).text
        assert "Instagram : panne simulée" in text and "Auditeurs mensuels Spotify" in text

    def test_total_failure_is_an_error(self, logged, api):
        api.failures["/artist/1"] = 500
        assert logged.post(f"{ARTIST}/load-data", data=ALL_SOURCES, headers=HTMX).status_code == 422

    def test_export(self, loaded):
        lines = loaded.get(f"{ARTIST}/export-csv").text.strip().splitlines()
        assert len(lines) == 401 and lines[0].startswith("date,spotify_listeners")


class TestQuota:
    """The plan allows about 1,000 calls a month: nothing may spend them behind the user's back."""

    def test_browsing_cached_artists_is_free(self, loaded, web, credentials, api, fake_model):
        loaded.get(ARTIST)  # the first visit reads the name and the picture
        api.requests.clear()
        credentials.save_credentials("app", "good-key")
        web.post("/auth/login-existing")
        for path in ("/", "/search/", ARTIST, f"{ARTIST}/data", f"{ARTIST}/export-csv", "/api/storage-stats"):
            assert loaded.get(path).status_code in (200, 302), path
        loaded.post(f"{ARTIST}/backtest", data=FORM, headers=HTMX)
        assert api.requests == []

    def test_typing_does_not_search(self, logged):
        page = logged.get("/search/").text
        assert "keyup changed" not in page and "Enter" in page

    def test_the_cost_is_announced(self, logged, storage, api):
        assert "Premier chargement" in logged.get(ARTIST).text
        logged.post(f"{ARTIST}/load-data", data=ALL_SOURCES, headers=HTMX)
        assert "Déjà à jour" in logged.get(ARTIST).text
        yesterday = api.today - timedelta(days=1)
        for key in SOURCES:
            storage.set_coverage(UUID, key, yesterday, yesterday)
        assert f"environ {len(SOURCES)} appels" in logged.get(ARTIST).text
        api.requests.clear()
        logged.post(f"{ARTIST}/load-data", data=ALL_SOURCES | {"lookback": "1"}, headers=HTMX)
        assert len(api.requests) == len(SOURCES)

    def test_the_remaining_quota_is_shown(self, loaded):
        assert "123 appels restants" in loaded.get("/api/storage-stats").text


class TestEvents:
    def test_add_and_delete(self, loaded, api, storage):
        event = {"day": (api.today + timedelta(days=20)).isoformat(), "kind": "single", "label": "<b>Été</b>"}
        text = loaded.post(f"{ARTIST}/events", data=event, headers=HTMX).text
        assert "&lt;b&gt;Été&lt;/b&gt;" in text
        assert "existe déjà" in loaded.post(f"{ARTIST}/events", data=event, headers=HTMX).text
        assert len(storage.load_user_events(UUID)) == 1
        loaded.post(f"{ARTIST}/events/delete", data=event, headers=HTMX)
        assert storage.load_user_events(UUID) == []

    @pytest.mark.parametrize("bad", [{"day": "demain", "kind": "single"}, {"day": "2027-01-01", "kind": "fête"}])
    def test_invalid(self, loaded, bad):
        assert loaded.post(f"{ARTIST}/events", data=bad, headers=HTMX).status_code == 422


FORM = {"target": "spotify_listeners", "horizon": "30", "model": "timessm-2"}


class TestForecast:
    def test_forecast_costs_no_api_call(self, loaded, api, fake_model):
        api.requests.clear()
        response = loaded.post(f"{ARTIST}/forecast", data=FORM, headers=HTMX)
        assert response.status_code == 200, response.text
        assert "TimeSSM-2" in response.text and "<html" not in response.text
        assert api.requests == []

    def test_every_option_together(self, loaded, api, fake_model):
        planned = {"day": (api.today + timedelta(days=5)).isoformat(), "kind": "single", "label": "Prochain"}
        loaded.post(f"{ARTIST}/events", data=planned, headers=HTMX)
        days = [api.today + timedelta(days=i) for i in range(-200, 31)]
        csv = "date;pub\n" + "\n".join(f"{day:%d/%m/%Y};{i},5" for i, day in enumerate(days))
        form = FORM | {"covariates": ["instagram_followers", "spotify_followers"], "use_events": "true"}
        response = loaded.post(
            f"{ARTIST}/forecast", data=form, files={"custom_file": ("pub.csv", csv.encode())}, headers=HTMX
        )
        assert response.status_code == 200, response.text
        with_covariates, alone = fake_model.calls
        assert with_covariates["target"].shape == (400,)
        assert with_covariates["past"].shape == (2, 400)
        assert with_covariates["known"].shape == (3, 430)  # single, 28 days after, CSV
        assert len(alone["past"]) == len(alone["known"]) == 0
        for name in ("Followers Instagram", "CSV : pub", "Calendrier : Single", "Prochain", "Sans covariables"):
            assert name in response.text

    def test_an_empty_file_field_is_ignored(self, loaded, fake_model):
        """Browsers send the field even when no file was chosen."""
        response = loaded.post(
            f"{ARTIST}/forecast", data=FORM, files={"custom_file": ("", b"")}, headers=HTMX
        )
        assert response.status_code == 200, response.text

    @pytest.mark.parametrize(
        "change",
        [{"model": "gpt"}, {"horizon": "0"}, {"horizon": "99999"}, {"context": "abc"}, {"target": "nope"}, {"context": "5"}],
    )
    def test_invalid_requests_are_explained(self, loaded, fake_model, change):
        response = loaded.post(f"{ARTIST}/forecast", data=FORM | change, headers=HTMX)
        assert response.status_code == 422 and "❌" in response.text

    def test_bad_csv_is_explained(self, loaded, fake_model):
        for route in ("forecast", "backtest"):
            response = loaded.post(
                f"{ARTIST}/{route}", data=FORM, files={"custom_file": ("x.csv", b"a,b\n1,2")}, headers=HTMX
            )
            assert response.status_code == 422 and "colonne « date »" in response.text

    def test_backtest(self, loaded, fake_model):
        form = FORM | {"covariates": "instagram_followers"}
        response = loaded.post(f"{ARTIST}/backtest", data=form, headers=HTMX)
        assert response.status_code == 200, response.text
        assert "Tout le contexte + covariables" in response.text and "meilleur" in response.text

    def test_a_slow_forecast_does_not_freeze_the_application(self, loaded, fake_model, monkeypatch):
        """Regression: the model ran in the event loop, so every other page hung meanwhile."""
        started, release = threading.Event(), threading.Event()
        original = fake_model._predict

        def slow(self, *args):
            started.set()
            assert release.wait(20)
            return original(self, *args)

        monkeypatch.setattr(fake_model, "_predict", slow)
        statuses = []
        forecast = threading.Thread(
            target=lambda: statuses.append(loaded.post(f"{ARTIST}/forecast", data=FORM, headers=HTMX).status_code)
        )
        forecast.start()
        try:
            assert started.wait(10)
            before = time.monotonic()
            assert loaded.get("/auth/login").status_code == 200
            assert time.monotonic() - before < 5 and not release.is_set()
        finally:
            release.set()
            forecast.join()
        assert statuses == [200]


def test_templates_only_use_pinned_scripts(web):
    """Floating CDN versions change under our feet."""
    urls = re.findall(r'src="(https://[^"]+)"', web.get("/auth/login").text)
    assert all(re.search(r"@\d+\.\d+\.\d+", url) for url in urls if "tailwindcss" not in url)
