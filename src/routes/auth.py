"""Authentication routes."""

from pathlib import Path

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from src.api.client import SoundchartsClient, SoundchartsAPIError
from src.dependencies import CredentialsManagerDep

router = APIRouter()
templates = Jinja2Templates(directory=Path(__file__).parent.parent / "templates")


@router.get("/login", response_class=HTMLResponse)
async def login_page(request: Request, credentials_manager: CredentialsManagerDep):
    """Render login page."""
    existing_creds = credentials_manager.load_credentials()
    return templates.TemplateResponse(
        "auth.html",
        {
            "request": request,
            "has_existing_creds": existing_creds is not None,
            "error": None,
        },
    )


@router.post("/login")
async def login(
    request: Request,
    credentials_manager: CredentialsManagerDep,
    app_id: str = Form(...),
    api_key: str = Form(...),
    save_credentials: bool = Form(False),
):
    """Handle login form submission."""
    try:
        client = SoundchartsClient(app_id, api_key)
        is_valid = client.validate_credentials()
        client.close()

        if not is_valid:
            return templates.TemplateResponse(
                "auth.html",
                {
                    "request": request,
                    "has_existing_creds": False,
                    "error": "Identifiants invalides",
                },
                status_code=400,
            )

        # Save to session
        request.session["authenticated"] = True
        request.session["credentials"] = {"app_id": app_id, "api_key": api_key}

        # Optionally save to disk
        if save_credentials:
            credentials_manager.save_credentials(app_id, api_key)

        return RedirectResponse(url="/search", status_code=302)

    except SoundchartsAPIError as e:
        return templates.TemplateResponse(
            "auth.html",
            {
                "request": request,
                "has_existing_creds": False,
                "error": f"Erreur API: {e.message}",
            },
            status_code=400,
        )


@router.post("/login-existing")
async def login_existing(request: Request, credentials_manager: CredentialsManagerDep):
    """Login with existing saved credentials."""
    creds = credentials_manager.load_credentials()
    if not creds:
        return RedirectResponse(url="/auth/login", status_code=302)

    app_id, api_key = creds

    try:
        client = SoundchartsClient(app_id, api_key)
        is_valid = client.validate_credentials()
        client.close()

        if is_valid:
            request.session["authenticated"] = True
            request.session["credentials"] = {"app_id": app_id, "api_key": api_key}
            return RedirectResponse(url="/search", status_code=302)
        else:
            credentials_manager.clear_credentials()
            return templates.TemplateResponse(
                "auth.html",
                {
                    "request": request,
                    "has_existing_creds": False,
                    "error": "Identifiants sauvegardés invalides",
                },
            )
    except Exception as e:
        return templates.TemplateResponse(
            "auth.html",
            {
                "request": request,
                "has_existing_creds": False,
                "error": str(e),
            },
        )


@router.get("/logout")
async def logout(request: Request):
    """Logout and clear session."""
    request.session.clear()
    return RedirectResponse(url="/auth/login", status_code=302)