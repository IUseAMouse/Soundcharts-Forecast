"""Authentication page for API credentials - Optimized."""

from typing import Callable

import streamlit as st

from src.data.storage import CredentialsManager


def render_auth_page(
    credentials_manager: CredentialsManager,
    on_success: Callable[[tuple[str, str]], None],
) -> tuple[str, str] | None:
    """
    Render the authentication page.

    Args:
        credentials_manager: CredentialsManager instance
        on_success: Callback called with (app_id, api_key) on successful auth

    Returns:
        Tuple of (app_id, api_key) if authenticated via existing creds, None otherwise
    """
    st.markdown(
        """
        <div style="text-align: center; padding: 2rem 0;">
            <h1 style="font-size: 3rem; margin-bottom: 0.5rem;">🎵</h1>
            <h2 style="
                background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                font-size: 2rem;
                margin-bottom: 0.5rem;
            ">Soundcharts Forecast</h2>
            <p style="color: #a1a1aa;">
                Connectez-vous avec vos identifiants API Soundcharts
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Check for existing credentials
    existing_creds = credentials_manager.load_credentials()
    
    # Track if we should show new credentials form
    if "show_new_creds_form" not in st.session_state:
        st.session_state.show_new_creds_form = False
    
    if existing_creds and not st.session_state.show_new_creds_form:
        st.info("🔑 Des identifiants sont déjà enregistrés.")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Utiliser les identifiants existants", type="primary", use_container_width=True):
                with st.spinner("Vérification des identifiants..."):
                    # Lazy import
                    from src.api.client import SoundchartsClient
                    
                    try:
                        client = SoundchartsClient(existing_creds[0], existing_creds[1])
                        if client.validate_credentials():
                            st.success("✅ Connexion réussie !")
                            client.close()
                            # Utilise callback au lieu de return + rerun dans app.py
                            on_success(existing_creds)
                            return existing_creds
                        else:
                            st.error("❌ Identifiants invalides. Veuillez les saisir à nouveau.")
                            credentials_manager.clear_credentials()
                            st.session_state.show_new_creds_form = True
                    except Exception as e:
                        st.error(f"❌ Erreur de connexion: {e}")
                        credentials_manager.clear_credentials()
                        st.session_state.show_new_creds_form = True
        
        with col2:
            def show_new_form():
                st.session_state.show_new_creds_form = True
            
            st.button(
                "Saisir de nouveaux identifiants", 
                use_container_width=True,
                on_click=show_new_form,
            )
        
        return None

    # Credential input form
    st.markdown("---")
    
    with st.form("credentials_form"):
        st.markdown("### 🔐 Identifiants API")
        
        app_id = st.text_input(
            "App ID",
            placeholder="VOTRENOM-API-123456",
            help="Votre identifiant d'application Soundcharts",
        )
        
        api_key = st.text_input(
            "API Key",
            type="password",
            placeholder="Votre clé API secrète",
            help="Votre clé API Soundcharts. Elle sera stockée localement uniquement.",
        )
        
        st.markdown(
            """
            <div style="
                background: rgba(99, 102, 241, 0.1);
                border: 1px solid rgba(99, 102, 241, 0.3);
                border-radius: 8px;
                padding: 1rem;
                margin: 1rem 0;
            ">
                <p style="margin: 0; color: #a1a1aa; font-size: 0.875rem;">
                    🔒 Vos identifiants sont stockés uniquement sur votre machine.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        
        submitted = st.form_submit_button("Se connecter", type="primary", use_container_width=True)
        
        if submitted:
            if not app_id or not api_key:
                st.error("❌ Veuillez remplir tous les champs.")
                return None
            
            with st.spinner("Vérification des identifiants..."):
                # Lazy import
                from src.api.client import SoundchartsClient, SoundchartsAPIError
                
                try:
                    client = SoundchartsClient(app_id, api_key)
                    is_valid = client.validate_credentials()
                    client.close()
                    
                    if is_valid:
                        credentials_manager.save_credentials(app_id, api_key)
                        st.success("✅ Connexion réussie !")
                        st.session_state.show_new_creds_form = False
                        on_success((app_id, api_key))
                        return (app_id, api_key)
                    else:
                        st.error("❌ Identifiants invalides.")
                        return None
                        
                except SoundchartsAPIError as e:
                    if e.status_code == 401:
                        st.error("❌ Identifiants invalides (401 Unauthorized).")
                    elif e.status_code == 403:
                        st.error("❌ Accès refusé (403 Forbidden).")
                    else:
                        st.error(f"❌ Erreur API: {e.message}")
                    return None
                    
                except Exception as e:
                    st.error(f"❌ Erreur de connexion: {str(e)}")
                    return None

    # Help section
    with st.expander("❓ Où trouver mes identifiants ?"):
        st.markdown(
            """
            1. Connectez-vous à votre compte [Soundcharts](https://app.soundcharts.com)
            2. Accédez aux paramètres → section "API"
            """
        )

    return None