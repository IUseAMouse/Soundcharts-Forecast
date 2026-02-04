"""JSON API routes for AJAX calls."""

from fastapi import APIRouter

from src.dependencies import CacheDep, ClientDep, StorageDep

router = APIRouter()


@router.get("/storage-stats")
async def get_storage_stats(storage: StorageDep):
    """Get storage statistics."""
    return storage.get_storage_stats()


@router.delete("/cache/{uuid}")
async def clear_artist_cache(uuid: str, cache: CacheDep):
    """Clear cache for a specific artist."""
    cache.clear_artist_cache(uuid)
    return {"status": "ok", "uuid": uuid}


@router.delete("/cache")
async def clear_all_cache(storage: StorageDep):
    """Clear all cached data."""
    for artist in storage.list_cached_artists():
        storage.delete_artist_data(artist.uuid)
    return {"status": "ok"}