"""Main Streamlit application - Optimized."""

import streamlit as st

# Configuration DOIT être la première commande Streamlit
st.set_page_config(
    page_title="Soundcharts Forecast",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="collapsed",
)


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
def get_storage():
    """Get storage instance (cached) - Lazy import."""
    from src.data.storage import DataStorage
    return DataStorage()


@st.cache_resource
def get_client(app_id: str, api_key: str):
    """Get or create the Soundcharts client (cached) - Lazy import."""
    from src.api.client import SoundchartsClient
    return SoundchartsClient(app_id, api_key)


@st.cache_resource
def get_cache(_client, _storage):
    """Get artist data cache (cached) - Lazy import."""
    from src.data.cache import ArtistDataCache
    return ArtistDataCache(_client, _storage)


@st.cache_resource
def get_credentials_manager():
    """Get credentials manager (cached) - Lazy import."""
    from src.data.storage import CredentialsManager
    return CredentialsManager()


# ============================================================================
# Callbacks (exécutés AVANT le rerun naturel)
# ============================================================================

def on_logout():
    """Callback for logout button."""
    st.session_state.authenticated = False
    st.session_state.credentials = None
    st.session_state.current_artist = None
    st.cache_resource.clear()


def on_clear_cache():
    """Callback for clear cache button."""
    st.cache_data.clear()
    st.session_state.artist_data = {}


def on_artist_selected(artist):
    """Callback when an artist is selected."""
    st.session_state.current_artist = artist


def on_go_back():
    """Callback to go back to search."""
    st.session_state.current_artist = None


def on_login_success(credentials: tuple[str, str]):
    """Callback when login succeeds."""
    st.session_state.authenticated = True
    st.session_state.credentials = credentials


# ============================================================================
# Sidebar (PAS de fragment - st.sidebar non supporté dans les fragments)
# ============================================================================

def render_sidebar():
    """Render sidebar content."""
    st.markdown("### ⚙️ Options")
    
    if st.session_state.authenticated:
        st.success("✅ Connecté")
        
        storage = get_storage()
        stats = storage.get_storage_stats()
        st.markdown(f"**Artistes en cache:** {stats['artist_count']}")
        st.markdown(f"**Espace utilisé:** {stats['total_size_mb']} MB")
        
        st.markdown("---")
        
        # Utiliser on_click au lieu de st.rerun()
        st.button(
            "🗑️ Vider le cache",
            on_click=on_clear_cache,
            key="sidebar_clear_cache",
        )
        
        st.button(
            "🚪 Déconnexion",
            on_click=on_logout,
            key="sidebar_logout",
        )


# ============================================================================
# Main Application
# ============================================================================

def main():
    """Main application entry point."""
    # Lazy import des styles
    from src.ui.styles import apply_custom_css, render_header
    
    apply_custom_css()
    init_session_state()
    
    # Render sidebar (dans le context manager, pas de fragment)
    with st.sidebar:
        render_sidebar()

    # Main content
    if not st.session_state.authenticated:
        # Lazy import de la page auth
        from src.ui.pages.auth import render_auth_page
        
        credentials_manager = get_credentials_manager()
        credentials = render_auth_page(credentials_manager, on_success=on_login_success)
        
        # Si credentials retourné directement (cas existant creds)
        if credentials and not st.session_state.authenticated:
            on_login_success(credentials)
            st.rerun()  # Un seul rerun nécessaire ici
    
    else:
        render_header()
        
        app_id, api_key = st.session_state.credentials
        client = get_client(app_id, api_key)
        storage = get_storage()
        cache = get_cache(client, storage)
        
        if st.session_state.current_artist is None:
            # Lazy import
            from src.ui.pages.search import render_search_page
            
            render_search_page(
                client, 
                cache,
                on_artist_selected=on_artist_selected,
            )
        
        else:
            # Lazy import
            from src.ui.pages.artist import render_artist_page
            
            render_artist_page(
                st.session_state.current_artist,
                client,
                cache,
                on_go_back=on_go_back,
            )


if __name__ == "__main__":
    main()