"""Main Streamlit application."""

import streamlit as st

from src.api.client import SoundchartsClient
from src.data.cache import ArtistDataCache
from src.data.storage import CredentialsManager, DataStorage
from src.ui.pages import render_artist_page, render_auth_page, render_search_page
from src.ui.styles import apply_custom_css, render_header


def init_session_state():
    """Initialize session state variables."""
    defaults = {
        "authenticated": False,
        "credentials": None,
        "current_artist": None,
        "page": "search",
        "artist_data": {},
        "last_lookback": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource
def get_client(app_id: str, api_key: str) -> SoundchartsClient:
    """Get or create the Soundcharts client (cached)."""
    return SoundchartsClient(app_id, api_key)


@st.cache_resource
def get_storage() -> DataStorage:
    """Get storage instance (cached)."""
    return DataStorage()


def main():
    """Main application entry point."""
    st.set_page_config(
        page_title="Soundcharts Forecast",
        page_icon="🎵",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    
    apply_custom_css()
    init_session_state()
    
    credentials_manager = CredentialsManager()
    storage = get_storage()

    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ Options")
        
        if st.session_state.authenticated:
            st.success("✅ Connecté")
            
            stats = storage.get_storage_stats()
            st.markdown(f"**Artistes en cache:** {stats['artist_count']}")
            st.markdown(f"**Espace utilisé:** {stats['total_size_mb']} MB")
            
            st.markdown("---")
            
            if st.button("🗑️ Vider le cache"):
                st.cache_data.clear()
                st.session_state.artist_data = {}
                st.success("Cache vidé!")
            
            if st.button("🚪 Déconnexion"):
                st.session_state.authenticated = False
                st.session_state.credentials = None
                st.session_state.current_artist = None
                st.cache_resource.clear()
                st.rerun()

    # Main content
    if not st.session_state.authenticated:
        credentials = render_auth_page(credentials_manager)
        
        if credentials:
            st.session_state.authenticated = True
            st.session_state.credentials = credentials
            st.rerun()
    
    else:
        render_header()
        
        app_id, api_key = st.session_state.credentials
        client = get_client(app_id, api_key)
        cache = ArtistDataCache(client, storage)
        
        if st.session_state.current_artist is None:
            selected_artist = render_search_page(client, cache)
            
            if selected_artist:
                st.session_state.current_artist = selected_artist
                st.rerun()
        
        else:
            go_back = render_artist_page(
                st.session_state.current_artist,
                client,
                cache,
            )
            
            if go_back:
                st.session_state.current_artist = None
                st.rerun()


if __name__ == "__main__":
    main()