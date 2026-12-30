"""Local cache of the Soundcharts data: fetches only the periods that are missing."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, timedelta

import polars as pl

from src.api.client import SoundchartsAPIError, SoundchartsClient
from src.api.models import Artist, StoredArtistMetadata
from src.data.events import Event, events_from_api
from src.data.sources import SOURCES, Source
from src.data.storage import DataStorage

# "As far back as possible". Soundcharts has no daily data before this.
HISTORY_START = date(2015, 1, 1)


@dataclass
class ArtistData:
    """Everything known about an artist."""

    frame: pl.DataFrame  # `date` and one column per metric
    events: list[Event] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class ArtistDataCache:
    """Reads artist data, from disk when possible and from the API otherwise."""

    # Days fetched again on each refresh, since recent values are sometimes revised.
    OVERLAP_DAYS = 7
    PARALLEL_SOURCES = 4
    # Reading the releases takes 2 calls and they rarely change.
    RELEASES_MAX_AGE_DAYS = 7

    def __init__(self, client: SoundchartsClient, storage: DataStorage | None = None):
        self.client = client
        self.storage = storage or DataStorage()

    def ensure_artist_metadata(self, artist: Artist) -> StoredArtistMetadata:
        """Record the artist in the index, or update it."""
        metadata = StoredArtistMetadata.from_artist(artist)
        self.storage.save_metadata(metadata)
        return metadata

    def load(
        self,
        uuid: str,
        lookback_days: int | None = None,
        sources: list[str] | None = None,
        force_refresh: bool = False,
    ) -> ArtistData:
        """Bring the cache up to date, then read it.

        Args:
            uuid: Artist UUID
            lookback_days: Days of history, or None for all of it
            sources: Keys of SOURCES to update (default: all)
            force_refresh: Download the whole period again
        """
        today = date.today()
        start = self._start(lookback_days, today)
        chosen = [SOURCES[key] for key in (SOURCES if sources is None else sources) if key in SOURCES]

        with ThreadPoolExecutor(max_workers=self.PARALLEL_SOURCES) as pool:
            results = pool.map(lambda source: self._update(uuid, source, start, today, force_refresh), chosen)
            warnings = [warning for warning in results if warning]
        if warning := self._update_releases(uuid, today, force_refresh):
            warnings.append(warning)

        data = self.read(uuid, lookback_days)
        data.warnings = warnings
        return data

    def refresh_cost(self, uuid: str) -> int | None:
        """API calls needed to bring what is already cached up to date. None if nothing is cached."""
        today = date.today()
        covered = [period for key in SOURCES if (period := self.storage.get_coverage(uuid, key))]
        if not covered:
            return None
        # Each page holds 100 days.
        calls = sum(
            1 + (today - end).days // 100 for _, end in covered if end < today
        )
        return calls + (0 if self._releases_are_recent(uuid, today) else 2)

    def _releases_are_recent(self, uuid: str, today: date) -> bool:
        _, fetched = self.storage.load_releases(uuid)
        return fetched is not None and (today - fetched).days < self.RELEASES_MAX_AGE_DAYS

    def read(self, uuid: str, lookback_days: int | None = None) -> ArtistData:
        """Read the cache without calling the API."""
        start = self._start(lookback_days, date.today())
        frame = pl.DataFrame(schema={"date": pl.Date})
        for key, source in SOURCES.items():
            series = self.storage.load_series(uuid, key)
            if series is None:
                continue
            columns = [c for c in source.columns.values() if c in series.columns and series[c].count() > 0]
            if columns:
                frame = frame.join(series.select("date", *columns), on="date", how="full", coalesce=True)
        events, _ = self.storage.load_releases(uuid)
        events = sorted([*events, *self.storage.load_user_events(uuid)], key=lambda event: event.date)
        return ArtistData(frame=frame.filter(pl.col("date") >= start).sort("date"), events=events)

    @staticmethod
    def _start(lookback_days: int | None, today: date) -> date:
        return HISTORY_START if lookback_days is None else max(HISTORY_START, today - timedelta(days=lookback_days))

    def _missing_periods(
        self, coverage: tuple[date, date] | None, start: date, today: date, force: bool
    ) -> list[tuple[date, date]]:
        """Periods to request so that the cache covers [start, today]."""
        if coverage is None or force:
            return [(start, today)]
        covered_from, covered_to = coverage
        periods = []
        if start < covered_from:
            periods.append((start, covered_from - timedelta(days=1)))
        if covered_to < today:
            periods.append((max(start, covered_to - timedelta(days=self.OVERLAP_DAYS)), today))
        return periods

    def _update(self, uuid: str, source: Source, start: date, today: date, force: bool) -> str | None:
        """Fetch what is missing for a source. Returns a warning if it could not."""
        coverage = self.storage.get_coverage(uuid, source.key)
        periods = self._missing_periods(coverage, start, today, force)
        if not periods:
            return None
        try:
            items = [
                item
                for period_start, period_end in periods
                for item in self.client.get_series(source.endpoint, uuid, period_start, period_end)
            ]
        except SoundchartsAPIError as e:
            if e.status_code != 404:  # 404: the artist is not on this platform
                return f"{source.label} : {e.message}"
            items = []

        merged = self._merge(self.storage.load_series(uuid, source.key), self._to_frame(items, source))
        self.storage.save_series(uuid, source.key, merged)
        covered_from = min(start, coverage[0]) if coverage else start
        self.storage.set_coverage(uuid, source.key, covered_from, today)
        return None

    def _update_releases(self, uuid: str, today: date, force: bool) -> str | None:
        if self._releases_are_recent(uuid, today) and not force:
            return None
        try:
            events = events_from_api(self.client.get_albums(uuid), self.client.get_events(uuid))
        except SoundchartsAPIError as e:
            return f"Sorties et concerts : {e.message}"
        self.storage.save_releases(uuid, events, today)
        return None

    @staticmethod
    def _to_frame(items: list[dict], source: Source) -> pl.DataFrame:
        rows = [
            {"date": date.fromisoformat(item["date"][:10])} | {column: item.get(name) for name, column in source.columns.items()}
            for item in items
        ]
        schema = {"date": pl.Date} | {column: pl.Float64 for column in source.columns.values()}
        return pl.DataFrame(rows, schema=schema, strict=False)

    @staticmethod
    def _merge(existing: pl.DataFrame | None, new: pl.DataFrame) -> pl.DataFrame:
        """Add new rows to the existing ones; on the same day, the new row wins."""
        if existing is not None:
            existing = existing.select(pl.col("date").cast(pl.Date), pl.exclude("date").cast(pl.Float64))
            new = pl.concat([existing, new], how="diagonal")
        return new.unique(subset="date", keep="last", maintain_order=True).sort("date")
