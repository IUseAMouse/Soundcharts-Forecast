"""FastAPI dependencies for dependency injection."""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from src.api.client import SoundchartsClient
from src.data.cache import ArtistDataCache
from src.data.storage import CredentialsManager, DataStorage


@lru_cache()
def get_storage() -> DataStorage:
    """Get singleton storage instance."""
    return DataStorage()


@lru_cache()
def get_credentials_manager() -> CredentialsManager:
    """Get singleton credentials manager."""
    return CredentialsManager()


def get_credentials(request: Request) -> tuple[str, str]:
    """Get credentials from session or raise 401."""
    creds = request.session.get("credentials")
    if not creds:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
        )
    return creds["app_id"], creds["api_key"]


def get_client(
    credentials: Annotated[tuple[str, str], Depends(get_credentials)],
) -> SoundchartsClient:
    """Get Soundcharts client with current credentials."""
    app_id, api_key = credentials
    return SoundchartsClient(app_id, api_key)


def get_cache(
    client: Annotated[SoundchartsClient, Depends(get_client)],
    storage: Annotated[DataStorage, Depends(get_storage)],
) -> ArtistDataCache:
    """Get artist data cache."""
    return ArtistDataCache(client, storage)


# Type aliases for cleaner route signatures
StorageDep = Annotated[DataStorage, Depends(get_storage)]
CredentialsManagerDep = Annotated[CredentialsManager, Depends(get_credentials_manager)]
ClientDep = Annotated[SoundchartsClient, Depends(get_client)]
CacheDep = Annotated[ArtistDataCache, Depends(get_cache)]