"""Soundcharts API client."""

from datetime import datetime, timedelta
from typing import Any

import httpx

from src.api.models import (
    Artist,
    ArtistSearchResult,
    InstagramData,
    SpotifyRetentionData,
)


class SoundchartsAPIError(Exception):
    """Custom exception for Soundcharts API errors."""

    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        self.message = message
        super().__init__(f"API Error {status_code}: {message}")


class SoundchartsClient:
    """Client for interacting with Soundcharts API."""

    BASE_URL = "https://customer.api.soundcharts.com"

    def __init__(self, app_id: str, api_key: str):
        """
        Initialize the Soundcharts client.

        Args:
            app_id: Soundcharts App ID (x-app-id header)
            api_key: Soundcharts API Key (x-api-key header)
        """
        self.app_id = app_id
        self.api_key = api_key
        self._client = httpx.Client(
            base_url=self.BASE_URL,
            headers={
                "x-app-id": app_id,
                "x-api-key": api_key,
            },
            timeout=30.0,
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        """Close the HTTP client."""
        self._client.close()

    def _request(self, method: str, endpoint: str, **kwargs) -> dict[str, Any]:
        """
        Make an API request.

        Args:
            method: HTTP method
            endpoint: API endpoint
            **kwargs: Additional arguments for httpx

        Returns:
            JSON response as dict

        Raises:
            SoundchartsAPIError: If the API returns an error
        """
        response = self._client.request(method, endpoint, **kwargs)

        if response.status_code != 200:
            try:
                error_detail = response.json().get("message", response.text)
            except Exception:
                error_detail = response.text
            raise SoundchartsAPIError(response.status_code, error_detail)

        return response.json()

    def validate_credentials(self) -> bool:
        """
        Validate API credentials by making a simple search request.

        Returns:
            True if credentials are valid

        Raises:
            SoundchartsAPIError: If credentials are invalid
        """
        try:
            # Simple search to validate credentials
            self._request("GET", "/api/v2/artist/search/test")
            return True
        except SoundchartsAPIError as e:
            if e.status_code in (401, 403):
                return False
            # Other errors might be OK (e.g., rate limiting)
            return True

    def search_artist(self, term: str) -> list[Artist]:
        """
        Search for artists by name.

        Args:
            term: Search term

        Returns:
            List of matching artists
        """
        response = self._request("GET", f"/api/v2/artist/search/{term}", params={"limit": 20},)
        result = ArtistSearchResult.model_validate(response)
        return result.items

    def get_artist_by_uuid(self, uuid: str) -> Artist:
        """
        Get artist details by UUID.

        Args:
            uuid: Artist UUID

        Returns:
            Artist object
        """
        response = self._request("GET", f"/api/v2/artist/{uuid}")
        return Artist.model_validate(response["object"])

    def get_instagram_audience(
        self,
        uuid: str,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> InstagramData:
        """
        Get Instagram audience data for an artist.

        Args:
            uuid: Artist UUID
            start_date: Start date for data (default: 1 year ago)
            end_date: End date for data (default: today)

        Returns:
            Instagram audience data
        """
        if end_date is None:
            end_date = datetime.now()
        if start_date is None:
            start_date = end_date - timedelta(days=365)

        params = {
            "startDate": start_date.strftime("%Y-%m-%d"),
            "endDate": end_date.strftime("%Y-%m-%d"),
        }

        response = self._request(
            "GET",
            f"/api/v2/artist/{uuid}/audience/instagram",
            params=params,
        )
        return InstagramData.model_validate(response)

    def get_spotify_retention(
        self,
        uuid: str,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> SpotifyRetentionData:
        """
        Get Spotify retention data (followers, listeners, conversion rate).

        Args:
            uuid: Artist UUID
            start_date: Start date for data (default: 6 months ago)
            end_date: End date for data (default: today)

        Returns:
            Spotify retention data
        """
        if end_date is None:
            end_date = datetime.now()
        if start_date is None:
            start_date = end_date - timedelta(days=365)

        params = {
            "startDate": start_date.strftime("%Y-%m-%d"),
            "endDate": end_date.strftime("%Y-%m-%d"),
        }

        response = self._request(
            "GET",
            f"/api/v2/artist/{uuid}/spotify/retention",
            params=params,
        )
        return SpotifyRetentionData.model_validate(response)


# Async version for future use
class AsyncSoundchartsClient:
    """Async client for Soundcharts API."""

    BASE_URL = "https://customer.api.soundcharts.com"

    def __init__(self, app_id: str, api_key: str):
        self.app_id = app_id
        self.api_key = api_key
        self._client = httpx.AsyncClient(
            base_url=self.BASE_URL,
            headers={
                "x-app-id": app_id,
                "x-api-key": api_key,
            },
            timeout=30.0,
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def close(self):
        await self._client.aclose()

    async def _request(self, method: str, endpoint: str, **kwargs) -> dict[str, Any]:
        response = await self._client.request(method, endpoint, **kwargs)

        if response.status_code != 200:
            try:
                error_detail = response.json().get("message", response.text)
            except Exception:
                error_detail = response.text
            raise SoundchartsAPIError(response.status_code, error_detail)

        return response.json()

    async def search_artist(self, term: str) -> list[Artist]:
        response = await self._request("GET", f"/api/v2/artist/search/{term}")
        result = ArtistSearchResult.model_validate(response)
        return result.items