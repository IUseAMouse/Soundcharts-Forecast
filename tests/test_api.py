"""Tests for the Soundcharts client."""

from datetime import date, timedelta

import httpx
import pytest

from src.api.client import SoundchartsAPIError, SoundchartsClient
from tests.conftest import UUID

LISTENING = "/api/v2/artist/{uuid}/streaming/spotify/listening"


@pytest.fixture
def client():
    with SoundchartsClient("app", "good-key") as client:
        yield client


def test_reads_every_page_in_order(client, api):
    """Regression: only the first 100 rows were read, so long histories were cut."""
    rows = client.get_series(LISTENING, UUID, api.today - timedelta(days=5000), api.today)
    assert len(rows) == 400
    assert [r["date"] for r in rows] == sorted(r["date"] for r in rows)
    assert len(api.requests) == 4


def test_pages_shorter_than_the_limit_do_not_stop_the_reading():
    """The real API returns pages with holes: 15 rows for a page of 100, then more pages."""
    def handler(request):
        offset = int(request.url.params["offset"])
        return httpx.Response(200, json={"items": [{"n": offset}], "page": {"total": 250}})

    with SoundchartsClient("app", "key", httpx.MockTransport(handler)) as client:
        assert [row["n"] for row in client.get_all_items("/x")] == [0, 100, 200]


def test_exact_multiple_of_the_page_size_costs_no_extra_call(client, api):
    api.fill(days=200)
    assert len(client.get_series(LISTENING, UUID, date(2015, 1, 1), api.today)) == 200
    assert len(api.requests) == 2


def test_quota_is_read(client, api):
    client.search_artist("x")
    client.get_albums(UUID)
    assert client.quota_remaining == 123


@pytest.mark.parametrize("term", ["AC/DC", "a?b=c", "Beyoncé", "../../secret"])
def test_search_term_is_escaped(client, api, term):
    client.search_artist(term)
    assert api.requests[-1].url.raw_path.split(b"?")[0].count(b"/") == 5
    assert api.requests[-1].url.path.endswith(term)


@pytest.mark.parametrize("status, calls", [(429, 3), (503, 3), (404, 1), (403, 1)])
def test_only_temporary_errors_are_retried(client, api, status, calls):
    api.failures["/search/"] = status
    with pytest.raises(SoundchartsAPIError) as error:
        client.search_artist("x")
    assert error.value.status_code == status
    assert error.value.message == "panne simulée"
    assert len(api.requests) == calls


def test_recovers_after_a_rate_limit():
    answers = iter([httpx.Response(429), httpx.Response(200, json={"items": []})])
    with SoundchartsClient("app", "key", httpx.MockTransport(lambda request: next(answers))) as client:
        assert client.search_artist("x") == []


def test_network_failure_becomes_an_api_error():
    def handler(request):
        raise httpx.ConnectError("no network")

    with SoundchartsClient("app", "key", httpx.MockTransport(handler)) as client:
        with pytest.raises(SoundchartsAPIError, match="injoignable"):
            client.search_artist("x")


def test_credentials(api):
    with SoundchartsClient("app", "good-key") as client:
        assert client.validate_credentials()
    with SoundchartsClient("app", "bad-key") as client:
        assert not client.validate_credentials()


def test_an_outage_is_not_reported_as_valid_credentials(client, api):
    api.failures["/search/"] = 500
    with pytest.raises(SoundchartsAPIError):
        client.validate_credentials()
