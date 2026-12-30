"""Search routes."""

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from src.api.client import SoundchartsAPIError
from src.dependencies import ClientDep, CredentialsDep, StorageDep
from src.templating import templates

router = APIRouter()


@router.get("/", response_class=HTMLResponse)
def search_page(request: Request, storage: StorageDep, _: CredentialsDep):
    """Render main search page."""
    artists = sorted(storage.list_cached_artists(), key=lambda artist: artist.name.lower())
    return templates.TemplateResponse(request, "search.html", {"cached_artists": artists})


@router.get("/results", response_class=HTMLResponse)
def search_results(request: Request, client: ClientDep, q: str = ""):
    """Search for artists (HTMX partial)."""
    q = q.strip()
    context: dict = {"results": [], "search_term": q}
    if len(q) >= 2:  # each search costs an API call
        try:
            context["results"] = client.search_artist(q)
        except SoundchartsAPIError as e:
            context["error"] = f"Erreur API : {e.message}"
    return templates.TemplateResponse(request, "partials/search_results.html", context)
