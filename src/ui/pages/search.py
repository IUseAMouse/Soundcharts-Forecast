"""Search page for finding artists."""

import streamlit as st

from src.api.client import SoundchartsClient, SoundchartsAPIError
from src.api.models import Artist, StoredArtistMetadata
from src.data.cache import ArtistDataCache
from src.ui.components import artist_card, info_message, error_message


def render_search_page(
    client: SoundchartsClient,
    cache: ArtistDataCache,
) -> Artist | None:
    """
    Render the artist search page.

    Args:
        client: Soundcharts API client
        cache: Artist data cache

    Returns:
        Selected Artist or None
    """
    st.markdown("## 🔍 Rechercher un artiste")
    
    # Initialize search results in session state
    if "search_results" not in st.session_state:
        st.session_state.search_results = []
    
    # Search input
    col1, col2 = st.columns([4, 1])
    
    with col1:
        search_term = st.text_input(
            "Nom de l'artiste",
            placeholder="Ex: Daft Punk, Taylor Swift, Stromae...",
            label_visibility="collapsed",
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
                emoji = "🎤"
                info_parts = []
                if metadata.country_code:
                    info_parts.append(metadata.country_code)
                if metadata.career_stage:
                    info_parts.append(metadata.career_stage.replace("_", " ").title())
                info_str = " • ".join(info_parts) if info_parts else ""
                
                st.markdown(f"**{emoji} {metadata.name}** {f'({info_str})' if info_str else ''}")
            
            with col2:
                if st.button("Ouvrir", key=f"cached_{metadata.uuid}", use_container_width=True):
                    try:
                        artist = client.get_artist_by_uuid(metadata.uuid)
                        return artist
                    except Exception:
                        return Artist(
                            uuid=metadata.uuid,
                            slug=metadata.slug,
                            name=metadata.name,
                            appUrl=f"https://app.soundcharts.com/app/artist/{metadata.slug}",
                            imageUrl=metadata.image_url,
                            countryCode=metadata.country_code,
                        )
        
        st.markdown("---")

    # Perform new search only when needed
    if search_term and (search_clicked or st.session_state.get("last_search") != search_term):
        st.session_state["last_search"] = search_term
        
        with st.spinner(f"Recherche de '{search_term}'..."):
            try:
                artists = client.search_artist(search_term)
                st.session_state.search_results = artists  # ← Store results
                
            except SoundchartsAPIError as e:
                error_message(
                    f"Erreur lors de la recherche",
                    details=f"Status {e.status_code}: {e.message}",
                )
                st.session_state.search_results = []
            except Exception as e:
                error_message(
                    "Erreur inattendue",
                    details=str(e),
                )
                st.session_state.search_results = []

    # Display results (always, if we have a matching search term)
    if search_term and st.session_state.get("last_search") == search_term:
        artists = st.session_state.search_results
        
        if not artists:
            info_message(f"Aucun artiste trouvé pour '{search_term}'")
        else:
            st.markdown(f"### Résultats ({len(artists)})")
            
            for artist in artists[:20]:
                st.markdown("---")
                selected = artist_card(artist, show_button=True)
                if selected:
                    # Clear search state before returning
                    st.session_state.search_results = []
                    st.session_state.pop("last_search", None)
                    return artist

    # Tips
    if not search_term and not cached_artists:
        st.markdown(
            """
            <div style="
                text-align: center;
                padding: 3rem;
                color: #a1a1aa;
            ">
                <p style="font-size: 3rem; margin-bottom: 1rem;">🎵</p>
                <p>Entrez le nom d'un artiste pour commencer</p>
                <p style="font-size: 0.875rem; margin-top: 1rem;">
                    Vous pourrez ensuite visualiser ses métriques Instagram et Spotify,<br>
                    et générer des prédictions sur les 6 prochains mois.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return None