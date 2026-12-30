"""Search page for finding artists - Optimized."""

from typing import Callable

import streamlit as st

from src.api.models import Artist


def render_search_page(
    client,  # SoundchartsClient
    cache,   # ArtistDataCache
    on_artist_selected: Callable[[Artist], None],
) -> None:
    """
    Render the artist search page.

    Args:
        client: Soundcharts API client
        cache: Artist data cache
        on_artist_selected: Callback when an artist is selected
    """
    from src.api.client import SoundchartsAPIError
    from src.ui.components import artist_card, info_message, error_message
    
    st.markdown("## 🔍 Rechercher un artiste")
    
    # Initialize search state
    if "search_results" not in st.session_state:
        st.session_state.search_results = []
    if "last_search" not in st.session_state:
        st.session_state.last_search = ""
    
    # Search input
    col1, col2 = st.columns([4, 1])
    
    with col1:
        search_term = st.text_input(
            "Nom de l'artiste",
            placeholder="Ex: Daft Punk, Taylor Swift, Stromae...",
            label_visibility="collapsed",
            key="artist_search_input",
        )
    
    with col2:
        search_clicked = st.button("Rechercher", type="primary", use_container_width=True)

    # Show cached artists
    cached_artists = cache.get_cached_artists()
    
    if cached_artists and not search_term:
        st.markdown("### 📁 Artistes en cache")
        st.caption("Ces artistes ont déjà des données enregistrées localement.")
        
        for metadata in sorted(cached_artists, key=lambda x: x.name):
            col1, col2 = st.columns([5, 1])
            
            with col1:
                info_parts = []
                if metadata.country_code:
                    info_parts.append(metadata.country_code)
                if metadata.career_stage:
                    info_parts.append(metadata.career_stage.replace("_", " ").title())
                info_str = " • ".join(info_parts) if info_parts else ""
                
                st.markdown(f"**🎤 {metadata.name}** {f'({info_str})' if info_str else ''}")
            
            with col2:
                # Créer une closure pour capturer metadata
                def make_callback(meta):
                    def callback():
                        try:
                            artist = client.get_artist_by_uuid(meta.uuid)
                        except Exception:
                            artist = Artist(
                                uuid=meta.uuid,
                                slug=meta.slug,
                                name=meta.name,
                                appUrl=f"https://app.soundcharts.com/app/artist/{meta.slug}",
                                imageUrl=meta.image_url,
                                countryCode=meta.country_code,
                            )
                        on_artist_selected(artist)
                    return callback
                
                st.button(
                    "Ouvrir", 
                    key=f"cached_{metadata.uuid}", 
                    use_container_width=True,
                    on_click=make_callback(metadata),
                )
        
        st.markdown("---")

    # Perform search
    if search_term and (search_clicked or st.session_state.last_search != search_term):
        st.session_state.last_search = search_term
        
        with st.spinner(f"Recherche de '{search_term}'..."):
            try:
                artists = client.search_artist(search_term)
                st.session_state.search_results = artists
                
            except SoundchartsAPIError as e:
                error_message(
                    f"Erreur lors de la recherche",
                    details=f"Status {e.status_code}: {e.message}",
                )
                st.session_state.search_results = []
            except Exception as e:
                error_message("Erreur inattendue", details=str(e))
                st.session_state.search_results = []

    # Display results
    if search_term and st.session_state.last_search == search_term:
        artists = st.session_state.search_results
        
        if not artists:
            info_message(f"Aucun artiste trouvé pour '{search_term}'")
        else:
            st.markdown(f"### Résultats ({len(artists)})")
            
            for artist in artists:
                st.markdown("---")
                
                # Affichage de la carte
                col1, col2 = st.columns([1, 4])
                
                with col1:
                    if artist.image_url:
                        st.image(artist.image_url, width=80)
                    else:
                        st.markdown("🎤", unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"### {artist.name}")
                    
                    subtitle_parts = []
                    if artist.country_code:
                        subtitle_parts.append(artist.country_code)
                    if artist.career_stage:
                        subtitle_parts.append(artist.career_stage.replace("_", " ").title())
                    st.caption(" • ".join(subtitle_parts) if subtitle_parts else "Artist")
                    
                    # Callback pour la sélection
                    def make_select_callback(a):
                        def callback():
                            st.session_state.search_results = []
                            st.session_state.last_search = ""
                            on_artist_selected(a)
                        return callback
                    
                    st.button(
                        "Voir les données →",
                        key=f"select_{artist.uuid}",
                        type="primary",
                        on_click=make_select_callback(artist),
                    )

    # Tips
    if not search_term and not cached_artists:
        st.markdown(
            """
            <div style="text-align: center; padding: 3rem; color: #a1a1aa;">
                <p style="font-size: 3rem; margin-bottom: 1rem;">🎵</p>
                <p>Entrez le nom d'un artiste pour commencer</p>
            </div>
            """,
            unsafe_allow_html=True,
        )