"""UI pages for the Streamlit app."""

from src.ui.pages.auth import render_auth_page
from src.ui.pages.search import render_search_page
from src.ui.pages.artist import render_artist_page

__all__ = [
    "render_auth_page",
    "render_search_page",
    "render_artist_page",
]