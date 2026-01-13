"""Pytest fixtures and configuration."""

from datetime import date, timedelta
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock, patch
import tempfile

import polars as pl
import pytest

from src.api.models import Artist, InstagramAudienceHistory, SpotifyMonthlyListenersHistory
from src.data.storage import CredentialsManager, DataStorage


# =============================================================================
# Sample Data Fixtures
# =============================================================================


@pytest.fixture
def sample_artist() -> Artist:
    """Create a sample artist for testing."""
    return Artist(
        uuid="test-artist-uuid-12345",
        slug="test-artist",
        name="Test Artist",
        appUrl="https://app.soundcharts.com/app/artist/test-artist",
        imageUrl="https://example.com/image.jpg",
        countryCode="US",
        careerStage="established",
        growthLevel="stable",
    )


@pytest.fixture
def sample_instagram_data() -> list[InstagramAudienceHistory]:
    """Create sample Instagram data for testing."""
    base_date = date.today() - timedelta(days=30)
    data = []
    
    for i in range(30):
        data.append(
            InstagramAudienceHistory(
                date=base_date + timedelta(days=i),
                followers=100000 + i * 100,
                followersGrowth=100 + i,
                mediaCount=500 + i,
                engagementRate=3.5 + (i * 0.01),
            )
        )
    
    return data


@pytest.fixture
def sample_spotify_data() -> list[SpotifyMonthlyListenersHistory]:
    """Create sample Spotify data for testing."""
    base_date = date.today() - timedelta(days=30)
    data = []
    
    for i in range(30):
        data.append(
            SpotifyMonthlyListenersHistory(
                date=base_date + timedelta(days=i),
                value=500000 + i * 1000,
            )
        )
    
    return data


@pytest.fixture
def sample_dataframe() -> pl.DataFrame:
    """Create a sample DataFrame for testing."""
    base_date = date.today() - timedelta(days=90)
    
    return pl.DataFrame({
        "date": [base_date + timedelta(days=i) for i in range(90)],
        "instagram_followers": [100000 + i * 100 for i in range(90)],
        "spotify_listeners": [500000 + i * 1000 for i in range(90)],
        "spotify_followers": [50000 + i * 50 for i in range(90)],
    })


@pytest.fixture
def sample_dataframe_with_gaps() -> pl.DataFrame:
    """Create a sample DataFrame with missing dates."""
    base_date = date.today() - timedelta(days=30)
    
    # Create data with gaps (skip every 3rd day)
    dates = []
    values = []
    
    for i in range(30):
        if i % 3 != 0:  # Skip every 3rd day
            dates.append(base_date + timedelta(days=i))
            values.append(100000 + i * 100)
    
    return pl.DataFrame({
        "date": dates,
        "value": values,
    })


# =============================================================================
# Storage Fixtures
# =============================================================================


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def temp_storage(temp_dir: Path) -> DataStorage:
    """Create a DataStorage instance with temporary directory."""
    return DataStorage(base_path=temp_dir)


@pytest.fixture
def temp_credentials_manager(temp_dir: Path) -> CredentialsManager:
    """Create a CredentialsManager with temporary directory."""
    return CredentialsManager(env_path=temp_dir / ".env")


# =============================================================================
# Mock Fixtures
# =============================================================================


@pytest.fixture
def mock_api_client() -> MagicMock:
    """Create a mock API client."""
    client = MagicMock()
    
    # Configure default return values
    client.validate_credentials.return_value = True
    client.search_artist.return_value = []
    client.get_artist_by_uuid.return_value = None
    client.get_instagram_audience_history.return_value = []
    client.get_spotify_monthly_listeners.return_value = []
    client.get_spotify_followers.return_value = []
    
    return client


@pytest.fixture
def mock_httpx_client() -> Generator[MagicMock, None, None]:
    """Mock httpx client for API testing."""
    with patch("httpx.Client") as mock:
        mock_instance = MagicMock()
        mock.return_value.__enter__ = MagicMock(return_value=mock_instance)
        mock.return_value.__exit__ = MagicMock(return_value=False)
        yield mock_instance


# =============================================================================
# Configuration
# =============================================================================


def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line("markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')")
    config.addinivalue_line("markers", "integration: marks tests as integration tests")
    config.addinivalue_line("markers", "api: marks tests that require API access")