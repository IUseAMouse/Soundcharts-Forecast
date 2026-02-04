"""Search routes."""

from pathlib import Path

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from src.api.client import SoundchartsAPIError
from src.dependencies import CacheDep, ClientDep

router = APIRouter()
templates = Jinja2Templates(directory=Path(__file__).parent.parent / "templates")


@router.get("/", response_class=HTMLResponse)
async def search_page(request: Request, cache: CacheDep):
    """Render main search page."""
    cached_artists = cache.get_cached_artists()
    return templates.TemplateResponse(
        "search.html",
        {
            "request": request,
            "cached_artists": sorted(cached_artists, key=lambda x: x.name),
            "results": [],
            "search_term": "",
            "error": None,
        },
    )


@router.get("/results", response_class=HTMLResponse)
async def search_results(
    request: Request,
    client: ClientDep,
    q: str = Query(..., min_length=1),
):
    """Search for artists (HTMX partial)."""
    try:
        artists = client.search_artist(q)
        return templates.TemplateResponse(
            "partials/search_results.html",
            {
                "request": request,
                "results": artists[:20],
                "search_term": q,
            },
        )
    except SoundchartsAPIError as e:
        return templates.TemplateResponse(
            "partials/search_results.html",
            {
                "request": request,
                "results": [],
                "search_term": q,
                "error": f"Erreur API: {e.message}",
            },
        )