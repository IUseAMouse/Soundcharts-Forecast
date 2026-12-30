"""Authentication routes."""

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from src.api.client import SoundchartsAPIError, SoundchartsClient
from src.dependencies import CredentialsManagerDep, close_session, open_session
from src.templating import templates

router = APIRouter()


def _login_page(request: Request, has_existing_creds: bool, error: str | None = None):
    return templates.TemplateResponse(
        request,
        "auth.html",
        {"has_existing_creds": has_existing_creds, "error": error},
        status_code=400 if error else 200,
    )


def _check(app_id: str, api_key: str) -> str | None:
    """Ask Soundcharts whether the credentials are valid. Returns an error message if not."""
    try:
        with SoundchartsClient(app_id, api_key) as client:
            return None if client.validate_credentials() else "Identifiants refusés par Soundcharts"
    except SoundchartsAPIError as e:
        return f"Erreur API : {e.message}"
    except UnicodeEncodeError:
        return "Les identifiants contiennent des caractères invalides"


@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request, credentials_manager: CredentialsManagerDep):
    """Render login page."""
    return _login_page(request, credentials_manager.load_credentials() is not None)


@router.post("/login")
def login(
    request: Request,
    credentials_manager: CredentialsManagerDep,
    app_id: str = Form(...),
    api_key: str = Form(...),
    save_credentials: bool = Form(False),
):
    """Handle login form submission."""
    app_id, api_key = app_id.strip(), api_key.strip()
    if error := _check(app_id, api_key):
        return _login_page(request, credentials_manager.load_credentials() is not None, error)
    if save_credentials:
        credentials_manager.save_credentials(app_id, api_key)
    open_session(request, app_id, api_key)
    return RedirectResponse("/search/", status_code=302)


@router.post("/login-existing")
def login_existing(request: Request, credentials_manager: CredentialsManagerDep):
    """Login with existing saved credentials."""
    credentials = credentials_manager.load_credentials()
    if not credentials:
        return RedirectResponse("/auth/login", status_code=302)
    # Not checked here: it would cost a call at every start. A refusal shows on the first request.
    open_session(request, *credentials)
    return RedirectResponse("/search/", status_code=302)


@router.get("/logout")
def logout(request: Request):
    """Logout and clear session."""
    close_session(request)
    return RedirectResponse("/auth/login", status_code=302)
