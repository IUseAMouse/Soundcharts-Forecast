"""FastAPI application entry point."""

import logging
import os
import secrets
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException
from starlette.middleware.sessions import SessionMiddleware

from src.dependencies import is_authenticated
from src.routes import api, artist, auth, search
from src.templating import templates

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Soundcharts Forecast",
    description="Forecasting app for artist metrics",
    version="0.3.0",
)

# The sessions live in memory, so a key drawn at startup loses nothing.
app.add_middleware(
    SessionMiddleware,
    secret_key=os.environ.get("SESSION_SECRET") or secrets.token_urlsafe(32),
    max_age=86400,  # 24 hours
    same_site="strict",
)

app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

app.include_router(auth.router, prefix="/auth", tags=["auth"])
app.include_router(search.router, prefix="/search", tags=["search"])
app.include_router(artist.router, prefix="/artist", tags=["artist"])
app.include_router(api.router, prefix="/api", tags=["api"])


@app.get("/")
def root(request: Request):
    """Redirect to search or auth based on session."""
    return RedirectResponse("/search/" if is_authenticated(request) else "/auth/login", status_code=302)


def _error(request: Request, message: str, code: int) -> Response:
    """An error as a full page, or as a fragment when HTMX asked."""
    template = "partials/error_partial.html" if request.headers.get("HX-Request") else "error.html"
    return templates.TemplateResponse(request, template, {"error": message, "code": code}, status_code=code)


@app.exception_handler(HTTPException)
def http_error_handler(request: Request, exc: HTTPException):
    if exc.status_code == 401:
        # HTMX ignores redirects to a page: it has to be told to leave the current one.
        if request.headers.get("HX-Request"):
            return Response(status_code=401, headers={"HX-Redirect": "/auth/login"})
        return RedirectResponse("/auth/login", status_code=302)
    return _error(request, "Page non trouvée" if exc.status_code == 404 else str(exc.detail), exc.status_code)


@app.exception_handler(RequestValidationError)
def validation_error_handler(request: Request, exc: RequestValidationError):
    fields = ", ".join(str(error["loc"][-1]) for error in exc.errors())
    return _error(request, f"Valeur invalide : {fields}", 422)


@app.exception_handler(Exception)
def server_error_handler(request: Request, exc: Exception):
    logger.error("Unhandled error on %s", request.url.path, exc_info=exc)
    return _error(request, f"Erreur inattendue ({type(exc).__name__}). Le détail est dans le terminal.", 500)
