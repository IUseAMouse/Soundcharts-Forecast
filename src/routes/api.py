"""JSON API routes for AJAX calls."""

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from src.dependencies import ArtistUuid, CredentialsDep, StorageDep

router = APIRouter()


@router.get("/storage-stats", response_class=HTMLResponse)
def get_storage_stats(storage: StorageDep, _: CredentialsDep):
    """Storage statistics, as the line shown in the sidebar."""
    stats = storage.get_storage_stats()
    quota = storage.load_quota()
    line = f"{stats['artist_count']} artiste(s) en cache · {stats['total_size_mb']} Mo"
    return line if quota is None else f"{line}<br>Quota Soundcharts : {quota} appels restants"


@router.delete("/cache/{uuid}")
def clear_artist_cache(uuid: ArtistUuid, storage: StorageDep, _: CredentialsDep):
    """Clear cache for a specific artist."""
    storage.delete_artist_data(uuid)
    return {"status": "ok", "uuid": uuid}


@router.delete("/cache")
def clear_all_cache(storage: StorageDep, _: CredentialsDep):
    """Clear all cached data."""
    for artist in storage.list_cached_artists():
        storage.delete_artist_data(artist.uuid)
    return {"status": "ok"}
