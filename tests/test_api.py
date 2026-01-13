"""Tests for the API client module."""

from datetime import date
from unittest.mock import MagicMock, patch
import json

import pytest

from src.api.client import SoundchartsClient, SoundchartsAPIError
from src.api.models import Artist


class TestSoundchartsClient:
    """Tests for SoundchartsClient."""

    def test_init(self):
        """Test client initialization."""
        client = SoundchartsClient("test-app-id", "test-api-key")
        
        assert client.app_id == "test-app-id"
        assert client.api_key == "test-api-key"
        assert client.base_url == "https://customer.api.soundcharts.com"
        
        client.close()

    def test_headers(self):
        """Test that headers are set correctly."""
        client = SoundchartsClient("test-app-id", "test-api-key")
        
        assert client.headers["x-app-id"] == "test-app-id"
        assert client.headers["x-api-key"] == "test-api-key"
        assert client.headers["Content-Type"] == "application/json"
        
        client.close()

    @patch("httpx.Client")
    def test_search_artist_success(self, mock_httpx):
        """Test successful artist search."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "items": [
                {
                    "uuid": "artist-uuid-123",
                    "slug": "test-artist",
                    "name": "Test Artist",
                    "appUrl": "https://app.soundcharts.com/app/artist/test-artist",
                    "imageUrl": None,
                    "countryCode": "US",
                }
            ]
        }
        
        mock_client_instance = MagicMock()
        mock_client_instance.get.return_value = mock_response
        mock_httpx.return_value.__enter__.return_value = mock_client_instance
        mock_httpx.return_value.__exit__.return_value = False
        
        client = SoundchartsClient("test-app-id", "test-api-key")
        artists = client.search_artist("Test")
        
        assert len(artists) == 1
        assert artists[0].name == "Test Artist"
        assert artists[0].uuid == "artist-uuid-123"
        
        client.close()

    @patch("httpx.Client")
    def test_search_artist_empty(self, mock_httpx):
        """Test artist search with no results."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"items": []}
        
        mock_client_instance = MagicMock()
        mock_client_instance.get.return_value = mock_response
        mock_httpx.return_value.__enter__.return_value = mock_client_instance
        mock_httpx.return_value.__exit__.return_value = False
        
        client = SoundchartsClient("test-app-id", "test-api-key")
        artists = client.search_artist("NonExistentArtist12345")
        
        assert artists == []
        
        client.close()

    @patch("httpx.Client")
    def test_api_error_handling(self, mock_httpx):
        """Test API error handling."""
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.text = "Unauthorized"
        mock_response.raise_for_status.side_effect = Exception("401 Unauthorized")
        
        mock_client_instance = MagicMock()
        mock_client_instance.get.return_value = mock_response
        mock_httpx.return_value.__enter__.return_value = mock_client_instance
        mock_httpx.return_value.__exit__.return_value = False
        
        client = SoundchartsClient("wrong-app-id", "wrong-api-key")
        
        with pytest.raises(SoundchartsAPIError) as exc_info:
            client.search_artist("Test")
        
        assert exc_info.value.status_code == 401
        
        client.close()

    @patch("httpx.Client")
    def test_validate_credentials_success(self, mock_httpx):
        """Test successful credential validation."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"items": []}
        
        mock_client_instance = MagicMock()
        mock_client_instance.get.return_value = mock_response
        mock_httpx.return_value.__enter__.return_value = mock_client_instance
        mock_httpx.return_value.__exit__.return_value = False
        
        client = SoundchartsClient("test-app-id", "test-api-key")
        result = client.validate_credentials()
        
        assert result is True
        
        client.close()

    @patch("httpx.Client")
    def test_validate_credentials_failure(self, mock_httpx):
        """Test failed credential validation."""
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.text = "Unauthorized"
        mock_response.raise_for_status.side_effect = Exception("401")
        
        mock_client_instance = MagicMock()
        mock_client_instance.get.return_value = mock_response
        mock_httpx.return_value.__enter__.return_value = mock_client_instance
        mock_httpx.return_value.__exit__.return_value = False
        
        client = SoundchartsClient("wrong-app-id", "wrong-api-key")
        result = client.validate_credentials()
        
        assert result is False
        
        client.close()


class TestSoundchartsAPIError:
    """Tests for SoundchartsAPIError."""

    def test_error_properties(self):
        """Test error properties."""
        error = SoundchartsAPIError(
            message="Test error",
            status_code=404,
            endpoint="/api/test",
        )
        
        assert error.message == "Test error"
        assert error.status_code == 404
        assert error.endpoint == "/api/test"
        assert "Test error" in str(error)

    def test_error_without_optional_fields(self):
        """Test error without optional fields."""
        error = SoundchartsAPIError(message="Simple error")
        
        assert error.message == "Simple error"
        assert error.status_code is None
        assert error.endpoint is None