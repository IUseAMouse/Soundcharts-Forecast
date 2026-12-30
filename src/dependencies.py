"""FastAPI dependencies for dependency injection."""

import secrets
from collections.abc import Iterator
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException, Path, Request, status

from src.api.client import SoundchartsClient
from src.data.cache import ArtistDataCache
from src.data.storage import CredentialsManager, DataStorage

# Credentials stay in the memory of the server. The session cookie is signed but readable,
# so it only carries a random identifier.
_sessions: dict[str, tuple[str, str]] = {}


def open_session(request: Request, app_id: str, api_key: str) -> None:
    close_session(request)
    session_id = secrets.token_urlsafe(32)
    _sessions[session_id] = (app_id, api_key)
    request.session["id"] = session_id


def close_session(request: Request) -> None:
    _sessions.pop(request.session.get("id", ""), None)
    request.session.clear()


def is_authenticated(request: Request) -> bool:
    return request.session.get("id") in _sessions


@lru_cache
def get_storage() -> DataStorage:
    """Get singleton storage instance."""
    return DataStorage()


@lru_cache
def get_credentials_manager() -> CredentialsManager:
    """Get singleton credentials manager."""
    return CredentialsManager()


def get_credentials(request: Request) -> tuple[str, str]:
    """Get credentials of the session or raise 401."""
    if not is_authenticated(request):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    return _sessions[request.session["id"]]


def get_client(
    credentials: Annotated[tuple[str, str], Depends(get_credentials)],
    storage: Annotated[DataStorage, Depends(get_storage)],
) -> Iterator[SoundchartsClient]:
    """Get a Soundcharts client, closed at the end of the request."""
    with SoundchartsClient(*credentials) as client:
        yield client
        storage.save_quota(client.quota_remaining)


def get_cache(
    client: Annotated[SoundchartsClient, Depends(get_client)],
    storage: Annotated[DataStorage, Depends(get_storage)],
) -> ArtistDataCache:
    """Get artist data cache."""
    return ArtistDataCache(client, storage)


UUID_PATTERN = r"^[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$"

# Type aliases for cleaner route signatures
ArtistUuid = Annotated[str, Path(pattern=UUID_PATTERN)]
StorageDep = Annotated[DataStorage, Depends(get_storage)]
CredentialsManagerDep = Annotated[CredentialsManager, Depends(get_credentials_manager)]
CredentialsDep = Annotated[tuple[str, str], Depends(get_credentials)]
ClientDep = Annotated[SoundchartsClient, Depends(get_client)]
CacheDep = Annotated[ArtistDataCache, Depends(get_cache)]
