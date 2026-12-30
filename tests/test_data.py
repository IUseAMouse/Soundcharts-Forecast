"""Tests for the storage and the cache."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import polars as pl
import pytest

from src.api.client import SoundchartsClient
from src.api.models import StoredArtistMetadata
from src.data.cache import HISTORY_START, ArtistDataCache
from src.data.events import Event, events_from_api
from tests.conftest import UUID


@pytest.fixture
def cache(storage):
    with SoundchartsClient("app", "good-key") as client:
        yield ArtistDataCache(client, storage)


def metadata(i: int) -> StoredArtistMetadata:
    return StoredArtistMetadata(uuid=f"{i:08d}-2222-3333-4444-555555555555", slug=f"a{i}", name=f"Artiste {i}")


class TestCredentials:
    def test_round_trip(self, credentials):
        assert credentials.load_credentials() is None
        credentials.save_credentials("app", "key=with=equals")
        assert credentials.load_credentials() == ("app", "key=with=equals")

    def test_saving_keeps_the_rest_of_the_file(self, credentials):
        credentials.env_path.write_text("# note\nHF_TOKEN=abc\nSOUNDCHARTS_APP_ID=old\n")
        credentials.save_credentials("new", "key")
        text = credentials.env_path.read_text()
        assert "HF_TOKEN=abc" in text and "# note" in text and "old" not in text

    def test_quotes_are_ignored(self, credentials):
        credentials.env_path.write_text("SOUNDCHARTS_APP_ID=\"app\"\nSOUNDCHARTS_API_KEY='key'\n")
        assert credentials.load_credentials() == ("app", "key")

    def test_a_line_break_cannot_inject_a_variable(self, credentials):
        with pytest.raises(ValueError):
            credentials.save_credentials("app\nEVIL=1", "key")


class TestStorage:
    def test_concurrent_saves_lose_nothing(self, storage):
        """Regression: parallel writes of the index dropped artists."""
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda i: storage.save_metadata(metadata(i)), range(40)))
        assert len(storage.list_cached_artists()) == 40

    def test_concurrent_coverage_updates_lose_nothing(self, storage):
        day = date(2026, 1, 1)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda i: storage.set_coverage(UUID, f"s{i}", day, day), range(30)))
        assert all(storage.get_coverage(UUID, f"s{i}") == (day, day) for i in range(30))

    def test_an_unreadable_index_is_kept_aside(self, storage):
        storage.metadata_file.write_text("{broken")
        storage.save_metadata(metadata(1))
        assert len(storage.list_cached_artists()) == 1
        assert storage.metadata_file.with_suffix(".corrupt.json").read_text() == "{broken"

    @pytest.mark.parametrize("uuid", ["../../etc", "", "x", UUID + "/.."])
    def test_paths_outside_the_cache_are_refused(self, storage, uuid):
        with pytest.raises(ValueError):
            storage.load_series(uuid, "instagram")

    def test_reading_creates_nothing(self, storage):
        assert storage.load_series(UUID, "instagram") is None
        assert storage.get_storage_stats()["artist_count"] == 0

    def test_deleting_an_artist_keeps_the_events_typed_by_hand(self, storage):
        event = Event(date=date(2027, 1, 1), kind="album", label="LP")
        storage.save_user_events(UUID, [event])
        storage.set_coverage(UUID, "instagram", date(2026, 1, 1), date(2026, 1, 2))
        storage.delete_artist_data(UUID)
        assert storage.get_coverage(UUID, "instagram") is None
        assert storage.load_user_events(UUID) == [event]


class TestCache:
    def test_loads_the_whole_history(self, cache, api):
        data = cache.load(UUID)
        assert len(data.frame) == 400
        assert data.warnings == []  # platforms without the artist answer 404: not a problem
        assert data.frame["spotify_listeners"].null_count() == 0
        assert data.frame["instagram_followers"].count() == 134
        assert "instagram_likes" not in data.frame.columns  # never filled

    def test_second_load_is_free(self, cache, api):
        cache.load(UUID)
        api.requests.clear()
        assert len(cache.load(UUID).frame) == 400
        assert api.requests == []

    def test_a_longer_period_completes_a_shorter_one(self, cache, api):
        """Regression: after loading 3 months, asking for more returned the same 3 months."""
        assert len(cache.load(UUID, lookback_days=90).frame) == 91
        api.requests.clear()
        assert len(cache.load(UUID).frame) == 400
        listening = [r for r in api.requests if r.url.path.endswith("listening")]
        assert {r.url.params["endDate"] for r in listening} == {(api.today - timedelta(days=91)).isoformat()}

    def test_refresh_only_asks_for_recent_days(self, cache, api, storage):
        cache.load(UUID, sources=["spotify_listeners"])
        yesterday = api.today - timedelta(days=1)
        storage.set_coverage(UUID, "spotify_listeners", HISTORY_START, yesterday)
        api.requests.clear()
        api.series["streaming/spotify/listening"][-1]["value"] = 9999  # revised by Soundcharts
        frame = cache.load(UUID, sources=["spotify_listeners"]).frame
        assert frame["spotify_listeners"][-1] == 9999 and len(frame) == 400
        listening = [r for r in api.requests if r.url.path.endswith("listening")]
        assert [r.url.params["startDate"] for r in listening] == [(yesterday - timedelta(days=7)).isoformat()]

    def test_a_failing_source_is_reported_and_retried(self, cache, api):
        api.failures["audience/instagram"] = 500
        data = cache.load(UUID)
        assert len(data.warnings) == 1 and "Instagram" in data.warnings[0]
        assert "spotify_listeners" in data.frame.columns
        api.failures.clear()
        assert "instagram_followers" in cache.load(UUID).frame.columns

    def test_a_failed_refresh_keeps_the_cached_data(self, cache, api):
        cache.load(UUID)
        api.failures["audience/instagram"] = 500
        assert cache.load(UUID, force_refresh=True).frame["instagram_followers"].count() == 134

    def test_files_of_the_previous_version_are_completed(self, cache, storage, api):
        """The old cache has no coverage, integer columns, and stops after 100 rows."""
        old = pl.DataFrame({"date": [date(2014, 5, 1)], "instagram_followers": [7], "instagram_posts": [1]})
        storage.save_series(UUID, "instagram", old)
        cache.load(UUID, sources=["instagram"])
        assert storage.load_series(UUID, "instagram")["instagram_followers"].count() == 135

    def test_only_the_chosen_sources_are_fetched(self, cache, api):
        cache.load(UUID, sources=["instagram"])
        assert not any("listening" in path for path in api.paths())

    def test_events_are_merged_and_sorted(self, cache, storage, api):
        planned = Event(date=api.today + timedelta(days=30), kind="album", label="LP")
        storage.save_user_events(UUID, [planned])
        events = cache.load(UUID).events
        assert [e.label for e in events] == ["Premier", "LP"]  # the compilation is left out


def test_events_from_api_survives_incomplete_rows():
    events = events_from_api(
        [{"name": None, "type": "", "releaseDate": "2026-01-02T00:00:00+00:00"}, {"name": "x", "type": "single", "releaseDate": None}],
        [{"name": "Olympia", "date": "2026-01-01"}, {"name": "Annulé", "date": "2026-03-01", "status": "cancelled"}],
    )
    assert [(e.kind, e.label) for e in events] == [("concert", "Olympia"), ("single", "")]
