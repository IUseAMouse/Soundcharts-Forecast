"""Soundcharts API client."""

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Any
from urllib.parse import quote

import httpx

from src.api.models import Artist, ArtistSearchResult

PAGE_SIZE = 100  # maximum allowed by the API


class SoundchartsAPIError(Exception):
    """Custom exception for Soundcharts API errors."""

    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        self.message = message
        super().__init__(f"API Error {status_code}: {message}")


class SoundchartsClient:
    """Client for interacting with Soundcharts API."""

    BASE_URL = "https://customer.api.soundcharts.com"
    MAX_ATTEMPTS = 3
    PARALLEL_PAGES = 4

    def __init__(self, app_id: str, api_key: str, transport: httpx.BaseTransport | None = None):
        """
        Args:
            app_id: Soundcharts App ID (x-app-id header)
            api_key: Soundcharts API Key (x-api-key header)
            transport: Custom HTTP transport, used by the tests
        """
        self.quota_remaining: int | None = None
        self._client = httpx.Client(
            base_url=self.BASE_URL,
            headers={"x-app-id": app_id, "x-api-key": api_key},
            timeout=30.0,
            transport=transport,
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        """Close the HTTP client."""
        self._client.close()

    def _request(self, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """GET an endpoint, retrying rate limits and server errors.

        Raises:
            SoundchartsAPIError: If the API returns an error (status 0: unreachable)
        """
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            last_attempt = attempt == self.MAX_ATTEMPTS
            try:
                response = self._client.get(endpoint, params=params)
            except httpx.HTTPError as e:
                if last_attempt:
                    raise SoundchartsAPIError(0, f"Soundcharts est injoignable ({type(e).__name__})") from e
            else:
                quota = response.headers.get("x-quota-remaining", "")
                if quota.isdigit():
                    self.quota_remaining = int(quota)
                if response.status_code == 200:
                    return response.json()
                retryable = response.status_code == 429 or response.status_code >= 500
                if last_attempt or not retryable:
                    raise SoundchartsAPIError(response.status_code, self._error_message(response))
            time.sleep(0.5 * 2**attempt)
        raise AssertionError("unreachable")

    @staticmethod
    def _error_message(response: httpx.Response) -> str:
        """Extract the message from either error format used by the API."""
        try:
            body = response.json()
        except ValueError:
            return response.text[:200]
        if isinstance(body, dict):
            errors = body.get("errors")
            if errors and isinstance(errors, list) and isinstance(errors[0], dict):
                return str(errors[0].get("message", errors[0]))
            if body.get("message"):
                return str(body["message"])
        return str(body)[:200]

    def get_all_items(self, endpoint: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Read every page of a collection.

        The API returns at most 100 rows per call. Pages are counted from `page.total` and
        not from their length: some endpoints return fewer rows than the page they cover.
        """
        params = {**(params or {}), "limit": PAGE_SIZE}
        first = self._request(endpoint, {**params, "offset": 0})
        items = list(first.get("items") or [])
        total = (first.get("page") or {}).get("total") or 0
        offsets = range(PAGE_SIZE, total, PAGE_SIZE)
        if offsets:
            with ThreadPoolExecutor(max_workers=self.PARALLEL_PAGES) as pool:
                pages = pool.map(lambda offset: self._request(endpoint, {**params, "offset": offset}), offsets)
                for page in pages:
                    items.extend(page.get("items") or [])
        return items

    def validate_credentials(self) -> bool:
        """Validate API credentials by making a simple search request.

        Returns:
            False if the API rejects them

        Raises:
            SoundchartsAPIError: If the API could not be asked
        """
        try:
            self._request("/api/v2/artist/search/test", {"limit": 1})
            return True
        except SoundchartsAPIError as e:
            if e.status_code in (401, 403):
                return False
            if e.status_code == 429:  # known to the API, only throttled
                return True
            raise

    def search_artist(self, term: str) -> list[Artist]:
        """Search for artists by name."""
        response = self._request(f"/api/v2/artist/search/{quote(term, safe='')}", {"limit": 20})
        return ArtistSearchResult.model_validate(response).items

    def get_artist_by_uuid(self, uuid: str) -> Artist:
        """Get artist details by UUID."""
        return Artist.model_validate(self._request(f"/api/v2/artist/{uuid}")["object"])

    def get_series(self, endpoint: str, uuid: str, start: date, end: date) -> list[dict[str, Any]]:
        """Get every point of a time series between two dates, included."""
        return self.get_all_items(
            endpoint.format(uuid=uuid),
            {"startDate": start.isoformat(), "endDate": end.isoformat(), "sort": "asc"},
        )

    def get_albums(self, uuid: str) -> list[dict[str, Any]]:
        """Get the singles, EPs, albums and compilations of an artist."""
        return self.get_all_items(
            f"/api/v2.34/artist/{uuid}/albums", {"type": "all", "sortBy": "releaseDate", "sortOrder": "asc"}
        )

    def get_events(self, uuid: str) -> list[dict[str, Any]]:
        """Get the past and announced concerts and festivals of an artist."""
        return self.get_all_items(f"/api/v2/artist/{uuid}/events", {"type": "all", "sortOrder": "asc"})
