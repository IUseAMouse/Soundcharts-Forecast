"""FastAPI application entry point."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from src.routes import auth, search, artist, api


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    print("🚀 Soundcharts Forecast starting...")
    yield
    # Shutdown
    print("👋 Shutting down...")


app = FastAPI(
    title="Soundcharts Forecast",
    description="Forecasting app for artist metrics",
    version="0.2.0",
    lifespan=lifespan,
)

# Session middleware for auth state
app.add_middleware(
    SessionMiddleware,
    secret_key="your-secret-key-change-in-production",  # TODO: Use env var
    max_age=86400,  # 24 hours
)

# Static files
static_path = Path(__file__).parent / "static"
static_path.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_path), name="static")

# Templates
templates_path = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=templates_path)

# Include routers
app.include_router(auth.router, prefix="/auth", tags=["auth"])
app.include_router(search.router, prefix="/search", tags=["search"])
app.include_router(artist.router, prefix="/artist", tags=["artist"])
app.include_router(api.router, prefix="/api", tags=["api"])


@app.get("/")
async def root(request: Request):
    """Redirect to search or auth based on session."""
    if request.session.get("authenticated"):
        return RedirectResponse(url="/search", status_code=302)
    return RedirectResponse(url="/auth/login", status_code=302)


# Error handlers
@app.exception_handler(404)
async def not_found_handler(request: Request, exc):
    return templates.TemplateResponse(
        "error.html",
        {"request": request, "error": "Page non trouvée", "code": 404},
        status_code=404,
    )


@app.exception_handler(500)
async def server_error_handler(request: Request, exc):
    return templates.TemplateResponse(
        "error.html",
        {"request": request, "error": "Erreur serveur", "code": 500},
        status_code=500,
    )