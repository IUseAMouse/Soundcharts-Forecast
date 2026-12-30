"""Storage utilities for credentials and data persistence."""

import json
import os
import re
import shutil
import threading
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from src.api.models import StoredArtistMetadata
from src.data.events import Event

_UUID = re.compile(r"[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


def _write_atomic(path: Path, content: str) -> None:
    """Replace a file in one step, so that an interrupted write never leaves half of it."""
    temporary = path.with_name(f".{path.name}.{threading.get_ident()}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


class CredentialsManager:
    """
    Manage API credentials storage in .env file.
    
    Credentials are stored locally and NEVER pushed to git.
    """

    def __init__(self, env_path: Path | None = None):
        """
        Initialize credentials manager.

        Args:
            env_path: Path to .env file. Defaults to project root.
        """
        if env_path is None:
            # Find project root (where pyproject.toml is)
            current = Path(__file__).parent
            while current != current.parent:
                if (current / "pyproject.toml").exists():
                    break
                current = current.parent
            env_path = current / ".env"
        
        self.env_path = env_path

    def save_credentials(self, app_id: str, api_key: str) -> None:
        """
        Save credentials to the .env file, keeping its other lines.

        Args:
            app_id: Soundcharts App ID
            api_key: Soundcharts API Key
        """
        values = {"SOUNDCHARTS_APP_ID": app_id.strip(), "SOUNDCHARTS_API_KEY": api_key.strip()}
        if any("\n" in value or "\r" in value for value in values.values()):
            raise ValueError("Les identifiants ne peuvent pas contenir de retour à la ligne")

        lines = self.env_path.read_text(encoding="utf-8").splitlines() if self.env_path.exists() else []
        kept = [line for line in lines if line.split("=", 1)[0].strip() not in values]
        _write_atomic(self.env_path, "\n".join([*kept, *(f"{k}={v}" for k, v in values.items())]) + "\n")

    def load_credentials(self) -> tuple[str, str] | None:
        """
        Load credentials from .env file.

        Returns:
            Tuple of (app_id, api_key) or None if not found
        """
        if not self.env_path.exists():
            return None

        app_id = None
        api_key = None

        for line in self.env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("'\"")

            if key == "SOUNDCHARTS_APP_ID":
                app_id = value
            elif key == "SOUNDCHARTS_API_KEY":
                api_key = value

        if app_id and api_key:
            return (app_id, api_key)
        return None


class DataStorage:
    """
    Handle persistent storage of artist data.

    Directory structure:
        data/
        ├── artists_metadata.json     # Index of all cached artists
        └── artists/
            └── {uuid}/
                ├── {source}.parquet  # One per source of src.data.sources
                ├── coverage.json     # Period already requested from the API, per source
                ├── releases.json     # Releases and concerts known to Soundcharts
                └── events.json       # Events entered by the user
    """

    # Shared by every instance: they all write the same files.
    _lock = threading.RLock()

    def __init__(self, data_dir: Path | None = None):
        """
        Args:
            data_dir: Base directory for data storage. Defaults to ./data
        """
        self.data_dir = data_dir or Path(__file__).resolve().parents[2] / "data"
        self.artists_dir = self.data_dir / "artists"
        self.metadata_file = self.data_dir / "artists_metadata.json"
        self.artists_dir.mkdir(parents=True, exist_ok=True)

    def _artist_dir(self, uuid: str) -> Path:
        if not _UUID.fullmatch(uuid):
            raise ValueError("Identifiant d'artiste invalide")
        return self.artists_dir / uuid

    def _write(self, uuid: str, name: str, value: Any) -> None:
        directory = self._artist_dir(uuid)
        with self._lock:
            directory.mkdir(exist_ok=True)
            _write_atomic(directory / name, json.dumps(value, indent=2, ensure_ascii=False))

    def _read(self, uuid: str, name: str, default: Any) -> Any:
        path = self._artist_dir(uuid) / name
        with self._lock:
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default

    # ========================================================================
    # Metadata
    # ========================================================================

    def load_all_metadata(self) -> dict[str, StoredArtistMetadata]:
        """Load metadata for all cached artists, by UUID."""
        with self._lock:
            if not self.metadata_file.exists():
                return {}
            try:
                data = json.loads(self.metadata_file.read_text(encoding="utf-8"))
                return {uuid: StoredArtistMetadata.model_validate(meta) for uuid, meta in data.items()}
            except ValueError:
                # Keep the unreadable index: the next save would otherwise erase it.
                os.replace(self.metadata_file, self.metadata_file.with_suffix(".corrupt.json"))
                return {}

    def _save_all_metadata(self, metadata: dict[str, StoredArtistMetadata]) -> None:
        data = {uuid: meta.model_dump(mode="json") for uuid, meta in metadata.items()}
        _write_atomic(self.metadata_file, json.dumps(data, indent=2, ensure_ascii=False))

    def save_metadata(self, metadata: StoredArtistMetadata) -> None:
        """Save or update metadata for an artist."""
        with self._lock:
            self._save_all_metadata({**self.load_all_metadata(), metadata.uuid: metadata})

    def get_metadata(self, uuid: str) -> StoredArtistMetadata | None:
        """Get metadata for a specific artist."""
        return self.load_all_metadata().get(uuid)

    def list_cached_artists(self) -> list[StoredArtistMetadata]:
        """Get list of all cached artists."""
        return list(self.load_all_metadata().values())

    # ========================================================================
    # Time series
    # ========================================================================

    def save_series(self, uuid: str, source: str, df: pl.DataFrame) -> None:
        """Save the data of one source."""
        directory = self._artist_dir(uuid)
        directory.mkdir(exist_ok=True)
        temporary = directory / f".{source}.{threading.get_ident()}.tmp"
        df.write_parquet(temporary)
        os.replace(temporary, directory / f"{source}.parquet")

    def load_series(self, uuid: str, source: str) -> pl.DataFrame | None:
        """Load the data of one source, or None if it was never fetched."""
        path = self._artist_dir(uuid) / f"{source}.parquet"
        # Read into memory: Windows cannot replace a file that is still mapped.
        return pl.read_parquet(path.read_bytes()) if path.exists() else None

    def get_coverage(self, uuid: str, source: str) -> tuple[date, date] | None:
        """Period already requested from the API for a source, empty days included."""
        period = self._read(uuid, "coverage.json", {}).get(source)
        return (date.fromisoformat(period[0]), date.fromisoformat(period[1])) if period else None

    def set_coverage(self, uuid: str, source: str, start: date, end: date) -> None:
        with self._lock:
            coverage = self._read(uuid, "coverage.json", {})
            coverage[source] = [start.isoformat(), end.isoformat()]
            self._write(uuid, "coverage.json", coverage)

    # ========================================================================
    # Events
    # ========================================================================

    def save_releases(self, uuid: str, events: list[Event], fetched: date) -> None:
        self._write(
            uuid, "releases.json",
            {"fetched": fetched.isoformat(), "events": [event.model_dump(mode="json") for event in events]},
        )

    def load_releases(self, uuid: str) -> tuple[list[Event], date | None]:
        """Releases known to Soundcharts, and the day they were fetched."""
        data = self._read(uuid, "releases.json", None)
        if data is None:
            return [], None
        return [Event.model_validate(event) for event in data["events"]], date.fromisoformat(data["fetched"])

    def save_user_events(self, uuid: str, events: list[Event]) -> None:
        self._write(uuid, "events.json", [event.model_dump(mode="json") for event in events])

    def load_user_events(self, uuid: str) -> list[Event]:
        return [Event.model_validate(event) for event in self._read(uuid, "events.json", [])]

    # ========================================================================
    # Utility Methods
    # ========================================================================

    def delete_artist_data(self, uuid: str) -> None:
        """Delete what was downloaded for an artist. The events entered by the user are kept:
        unlike the rest, they cannot be downloaded again."""
        with self._lock:
            directory = self._artist_dir(uuid)
            events = self.load_user_events(uuid)
            if directory.exists():
                shutil.rmtree(directory)
            if events:
                self.save_user_events(uuid, events)
            metadata = self.load_all_metadata()
            if metadata.pop(uuid, None):
                self._save_all_metadata(metadata)

    def save_quota(self, remaining: int | None) -> None:
        """Remember the quota announced by the API, so that showing it costs nothing."""
        if remaining is not None:
            with self._lock:
                _write_atomic(self.data_dir / "quota.json", json.dumps({"remaining": remaining}))

    def load_quota(self) -> int | None:
        path = self.data_dir / "quota.json"
        with self._lock:
            return json.loads(path.read_text())["remaining"] if path.exists() else None

    def get_storage_stats(self) -> dict:
        """Get statistics about stored data."""
        files = [file for file in self.artists_dir.rglob("*") if file.is_file()]
        return {
            "artist_count": len({file.relative_to(self.artists_dir).parts[0] for file in files}),
            "total_size_mb": round(sum(file.stat().st_size for file in files) / (1024 * 1024), 2),
        }
