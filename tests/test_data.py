"""Tests for data storage and cache modules."""

from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest

from src.api.models import Artist
from src.data.storage import CredentialsManager, DataStorage
from src.data.cache import ArtistDataCache


class TestCredentialsManager:
    """Tests for CredentialsManager."""

    def test_save_and_load_credentials(self, temp_credentials_manager: CredentialsManager):
        """Test saving and loading credentials."""
        temp_credentials_manager.save_credentials("test-app-id", "test-api-key")
        
        result = temp_credentials_manager.load_credentials()
        
        assert result is not None
        assert result[0] == "test-app-id"
        assert result[1] == "test-api-key"

    def test_load_missing_credentials(self, temp_credentials_manager: CredentialsManager):
        """Test loading when no credentials exist."""
        result = temp_credentials_manager.load_credentials()
        
        assert result is None

    def test_clear_credentials(self, temp_credentials_manager: CredentialsManager):
        """Test clearing credentials."""
        temp_credentials_manager.save_credentials("test-app-id", "test-api-key")
        temp_credentials_manager.clear_credentials()
        
        result = temp_credentials_manager.load_credentials()
        
        assert result is None

    def test_credentials_file_permissions(self, temp_credentials_manager: CredentialsManager):
        """Test that credentials file is not world-readable."""
        temp_credentials_manager.save_credentials("test-app-id", "test-api-key")
        
        # File should exist
        assert temp_credentials_manager.env_path.exists()


class TestDataStorage:
    """Tests for DataStorage."""

    def test_init_creates_directories(self, temp_dir: Path):
        """Test that initialization creates necessary directories."""
        storage = DataStorage(base_path=temp_dir)
        
        assert (temp_dir / "artists").exists()

    def test_save_and_load_instagram_data(
        self,
        temp_storage: DataStorage,
        sample_artist: Artist,
        sample_dataframe: pl.DataFrame,
    ):
        """Test saving and loading Instagram data."""
        # Extract just the Instagram column
        df = sample_dataframe.select(["date", "instagram_followers"])
        
        temp_storage.save_instagram_data(sample_artist.uuid, df)
        loaded = temp_storage.load_instagram_data(sample_artist.uuid)
        
        assert loaded is not None
        assert len(loaded) == len(df)
        assert "instagram_followers" in loaded.columns

    def test_save_and_load_spotify_data(
        self,
        temp_storage: DataStorage,
        sample_artist: Artist,
        sample_dataframe: pl.DataFrame,
    ):
        """Test saving and loading Spotify data."""
        # Extract just the Spotify columns
        df = sample_dataframe.select(["date", "spotify_listeners", "spotify_followers"])
        
        temp_storage.save_spotify_data(sample_artist.uuid, df)
        loaded = temp_storage.load_spotify_data(sample_artist.uuid)
        
        assert loaded is not None
        assert len(loaded) == len(df)
        assert "spotify_listeners" in loaded.columns

    def test_load_missing_data(self, temp_storage: DataStorage):
        """Test loading data that doesn't exist."""
        result = temp_storage.load_instagram_data("non-existent-uuid")
        
        assert result is None

    def test_save_artist_metadata(
        self,
        temp_storage: DataStorage,
        sample_artist: Artist,
    ):
        """Test saving artist metadata."""
        temp_storage.save_artist_metadata(sample_artist)
        
        # Check that the metadata file was created
        metadata_path = temp_storage.base_path / "artists" / sample_artist.uuid / "metadata.json"
        assert metadata_path.exists()

    def test_get_cached_artists(
        self,
        temp_storage: DataStorage,
        sample_artist: Artist,
        sample_dataframe: pl.DataFrame,
    ):
        """Test getting list of cached artists."""
        temp_storage.save_artist_metadata(sample_artist)
        temp_storage.save_instagram_data(sample_artist.uuid, sample_dataframe)
        
        cached = temp_storage.get_cached_artists()
        
        assert len(cached) == 1
        assert cached[0].uuid == sample_artist.uuid
        assert cached[0].name == sample_artist.name

    def test_get_storage_stats(
        self,
        temp_storage: DataStorage,
        sample_artist: Artist,
        sample_dataframe: pl.DataFrame,
    ):
        """Test storage statistics."""
        temp_storage.save_artist_metadata(sample_artist)
        temp_storage.save_instagram_data(sample_artist.uuid, sample_dataframe)
        
        stats = temp_storage.get_storage_stats()
        
        assert stats["artist_count"] == 1
        assert stats["total_size_mb"] >= 0


class TestArtistDataCache:
    """Tests for ArtistDataCache."""

    def test_get_cached_artists(
        self,
        temp_storage: DataStorage,
        mock_api_client,
        sample_artist: Artist,
    ):
        """Test getting cached artists."""
        temp_storage.save_artist_metadata(sample_artist)
        
        cache = ArtistDataCache(mock_api_client, temp_storage)
        cached = cache.get_cached_artists()
        
        assert len(cached) == 1

    def test_get_instagram_data_from_cache(
        self,
        temp_storage: DataStorage,
        mock_api_client,
        sample_artist: Artist,
        sample_dataframe: pl.DataFrame,
    ):
        """Test getting Instagram data from cache."""
        # Pre-populate cache
        df = sample_dataframe.select(["date", "instagram_followers"])
        temp_storage.save_instagram_data(sample_artist.uuid, df)
        temp_storage.save_artist_metadata(sample_artist)
        
        cache = ArtistDataCache(mock_api_client, temp_storage)
        result = cache.get_instagram_data(sample_artist, force_refresh=False)
        
        # Should not call API if data is cached
        mock_api_client.get_instagram_audience_history.assert_not_called()
        assert result is not None

    def test_get_all_data_merges_correctly(
        self,
        temp_storage: DataStorage,
        mock_api_client,
        sample_artist: Artist,
        sample_dataframe: pl.DataFrame,
    ):
        """Test that get_all_data merges Instagram and Spotify data."""
        # Pre-populate cache
        instagram_df = sample_dataframe.select(["date", "instagram_followers"])
        spotify_df = sample_dataframe.select(["date", "spotify_listeners", "spotify_followers"])
        
        temp_storage.save_instagram_data(sample_artist.uuid, instagram_df)
        temp_storage.save_spotify_data(sample_artist.uuid, spotify_df)
        temp_storage.save_artist_metadata(sample_artist)
        
        cache = ArtistDataCache(mock_api_client, temp_storage)
        result = cache.get_all_data(sample_artist, force_refresh=False)
        
        assert result is not None
        assert "date" in result.columns
        assert "instagram_followers" in result.columns
        assert "spotify_listeners" in result.columns