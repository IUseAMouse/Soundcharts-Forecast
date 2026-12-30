"""Artist detail page with data visualization and forecasting - Optimized."""

import hashlib
import logging
import traceback
from typing import Callable

import polars as pl
import streamlit as st

from src.api.models import Artist
from src.ui.components import (
    data_summary_card,
    error_message,
    forecast_chart,
    format_number,
    metric_card,
    metrics_chart,
    success_message,
)

logger = logging.getLogger(__name__)


# ============================================================================
# Cached Data Loading
# ============================================================================

@st.cache_data(ttl=300, show_spinner=False)
def load_artist_data(
    uuid: str,
    lookback_days: int,
    force_refresh: bool,
    _cache,  # Préfixé _ pour ne pas être hashé
) -> dict:
    """Load all artist data with caching."""
    from src.data.cache import (
        cached_get_all_data,
        cached_get_instagram_data,
        cached_get_spotify_data,
    )
    
    all_data_result = cached_get_all_data(
        uuid=uuid,
        lookback_days=lookback_days,
        force_refresh=force_refresh,
        _cache=_cache,
    )
    
    instagram_result = cached_get_instagram_data(
        uuid=uuid,
        lookback_days=lookback_days,
        force_refresh=force_refresh,
        _cache=_cache,
    )
    
    spotify_result = cached_get_spotify_data(
        uuid=uuid,
        lookback_days=lookback_days,
        force_refresh=force_refresh,
        _cache=_cache,
    )
    
    return {
        "all": all_data_result["data"] if all_data_result else None,
        "instagram": instagram_result,
        "spotify": spotify_result,
    }


# ============================================================================
# Fragment: Historical Data Tab
# ============================================================================

@st.fragment
def render_historical_tab(
    instagram_df: pl.DataFrame | None,
    spotify_df: pl.DataFrame | None,
    all_data: pl.DataFrame | None,
) -> None:
    """Render the historical data visualization tab - Fragment isolated."""
    
    if all_data is None or len(all_data) == 0:
        st.info("Aucune donnée historique disponible")
        return

    available_metrics = [col for col in all_data.columns if col != "date"]
    
    instagram_metrics = [m for m in available_metrics if m.startswith("instagram_")]
    spotify_metrics = [m for m in available_metrics if m.startswith("spotify_")]

    st.markdown("#### 📸 Instagram")
    if instagram_metrics:
        ig_data = all_data.select(["date"] + instagram_metrics)
        ig_filter = pl.lit(False)
        for col in instagram_metrics:
            ig_filter = ig_filter | pl.col(col).is_not_null()
        ig_data = ig_data.filter(ig_filter)
        
        if len(ig_data) > 0:
            metrics_chart(ig_data, instagram_metrics, title="Métriques Instagram")
        else:
            st.info("Pas de données Instagram")
    else:
        st.info("Pas de données Instagram")

    st.markdown("#### 🎧 Spotify")
    if spotify_metrics:
        sp_data = all_data.select(["date"] + spotify_metrics)
        sp_filter = pl.lit(False)
        for col in spotify_metrics:
            sp_filter = sp_filter | pl.col(col).is_not_null()
        sp_data = sp_data.filter(sp_filter)
        
        if len(sp_data) > 0:
            metrics_chart(sp_data, spotify_metrics, title="Métriques Spotify")
        else:
            st.info("Pas de données Spotify")
    else:
        st.info("Pas de données Spotify")


# ============================================================================
# Fragment: Forecast Tab (le plus important à isoler)
# ============================================================================

@st.cache_data(ttl=3600, show_spinner=False)
def run_forecast_cached(
    data_hash: str,
    all_data_dict: dict,
    target_column: str,
    horizon: int,
    num_samples: int,
) -> dict:
    """Run forecast with caching (1 hour TTL)."""
    try:
        from src.forecast.ttm import TTMForecaster
        
        all_data = pl.DataFrame(all_data_dict)
        forecaster = TTMForecaster(num_bootstrap_samples=num_samples)
        
        forecast_df = forecaster.forecast(
            df=all_data,
            target_column=target_column,
            horizon=horizon,
            num_samples=num_samples,
        )
        
        return {"success": True, "data": forecast_df.to_dict()}
    
    except Exception as e:
        return {"success": False, "error": str(e), "traceback": traceback.format_exc()}


@st.fragment
def render_forecast_tab(
    artist: Artist,
    all_data: pl.DataFrame | None,
) -> None:
    """Render the forecast tab - Fragment with isolated reruns."""
    
    if all_data is None or len(all_data) == 0:
        st.info("Chargez d'abord les données historiques pour générer des prédictions")
        return

    st.markdown(
        """
        #### 🔮 Prédictions TTM (Zero-Shot)
        
        Prédictions générées avec **IBM Granite TTM R2**, un modèle pré-entraîné 
        qui fonctionne sans entraînement sur vos données.
        """
    )

    available_metrics = [col for col in all_data.columns if col != "date"]
    
    # Filter metrics with enough non-null data
    valid_metrics = []
    for metric in available_metrics:
        non_null_count = all_data.select(pl.col(metric).is_not_null().sum()).item()
        if non_null_count >= 30:
            valid_metrics.append((metric, non_null_count))
    
    if not valid_metrics:
        st.warning(
            "Aucune métrique n'a suffisamment de données pour la prédiction. "
            "Il faut au minimum 30 points de données non-null."
        )
        return
    
    valid_metrics.sort(key=lambda x: x[1], reverse=True)
    metric_names = [m[0] for m in valid_metrics]
    
    # Tous les widgets du fragment - changements ici ne rerunnent QUE ce fragment
    selected_metric = st.selectbox(
        "Métrique à prédire",
        options=metric_names,
        format_func=lambda x: f"{x.replace('_', ' ').title()} ({dict(valid_metrics)[x]} points)",
        key="forecast_metric_select",
    )

    col1, col2 = st.columns(2)
    
    with col1:
        forecast_horizon = st.slider(
            "Horizon de prédiction (jours)",
            min_value=30,
            max_value=180,
            value=90,
            step=30,
            key="forecast_horizon_slider",
        )
    
    with col2:
        num_samples = st.slider(
            "Échantillons bootstrap",
            min_value=50,
            max_value=200,
            value=100,
            step=25,
            help="Plus d'échantillons = intervalles de confiance plus précis",
            key="forecast_samples_slider",
        )

    # Store forecast result in fragment-local state
    if "forecast_result" not in st.session_state:
        st.session_state.forecast_result = None

    if st.button("🚀 Générer la prédiction", type="primary", key="forecast_generate_btn"):
        forecast_data = all_data.select(["date", selected_metric]).filter(
            pl.col(selected_metric).is_not_null()
        )
        
        if len(forecast_data) < 30:
            st.error(f"Pas assez de données pour {selected_metric} après filtrage des nulls")
            return
        
        data_csv = forecast_data.write_csv()
        data_hash = hashlib.md5(
            f"{data_csv}_{selected_metric}_{forecast_horizon}_{num_samples}".encode()
        ).hexdigest()
        
        with st.spinner("Génération des prédictions..."):
            result = run_forecast_cached(
                data_hash=data_hash,
                all_data_dict=all_data.to_dict(),
                target_column=selected_metric,
                horizon=forecast_horizon,
                num_samples=num_samples,
            )
            
            # Store result for display
            st.session_state.forecast_result = {
                "result": result,
                "metric": selected_metric,
                "horizon": forecast_horizon,
                "all_data": all_data,
            }

    # Display results if available
    if st.session_state.forecast_result:
        result = st.session_state.forecast_result["result"]
        metric = st.session_state.forecast_result["metric"]
        horizon = st.session_state.forecast_result["horizon"]
        data = st.session_state.forecast_result["all_data"]
        
        if not result["success"]:
            error_message("Erreur lors de la génération", details=result["error"])
            with st.expander("🔧 Full Traceback"):
                st.code(result["traceback"], language="python")
        else:
            forecast_df = pl.DataFrame(result["data"])
            
            historical_df = data.select(["date", metric]).filter(
                pl.col(metric).is_not_null()
            )
            
            forecast_chart(
                historical_df=historical_df,
                forecast_df=forecast_df,
                metric=metric,
                title="Prédiction TTM",
            )
            
            render_forecast_summary(historical_df, forecast_df, metric, horizon)


def render_forecast_summary(
    historical_df: pl.DataFrame,
    forecast_df: pl.DataFrame,
    selected_metric: str,
    forecast_horizon: int,
) -> None:
    """Render forecast summary metrics."""
    st.markdown("##### 📊 Résumé de la prédiction")
    
    last_value = historical_df.sort("date").tail(1).select(selected_metric).item()
    final_row = forecast_df.sort("date").tail(1).row(0, named=True)
    final_median = final_row["median"]
    
    change_pct = ((final_median - last_value) / last_value) * 100 if last_value else 0
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Valeur actuelle", format_number(last_value))
    with col2:
        st.metric(
            f"Prédiction à {forecast_horizon}j",
            format_number(final_median),
            delta=f"{change_pct:+.1f}%",
        )
    with col3:
        st.metric(
            "Intervalle 90%",
            f"{format_number(final_row['q5'])} - {format_number(final_row['q95'])}",
        )


# ============================================================================
# Fragment: Raw Data Tab
# ============================================================================

@st.fragment
def render_data_tab(all_data: pl.DataFrame | None) -> None:
    """Render the raw data tab - Fragment isolated."""
    
    if all_data is None or len(all_data) == 0:
        st.info("Aucune donnée disponible")
        return

    st.markdown("#### 📋 Données brutes")
    
    total_rows = len(all_data)
    
    with st.expander("📊 Qualité des données", expanded=False):
        quality_data = []
        for col in all_data.columns:
            if col != "date":
                non_null = all_data.select(pl.col(col).is_not_null().sum()).item()
                pct = (non_null / total_rows) * 100
                quality_data.append({"Métrique": col, "Points": non_null, "Couverture": f"{pct:.0f}%"})
        
        if quality_data:
            st.dataframe(pl.DataFrame(quality_data).to_pandas(), use_container_width=True)
    
    st.caption(f"**{total_rows} lignes**")
    
    st.dataframe(
        all_data.to_pandas(),
        use_container_width=True,
        height=400,
    )
    
    csv = all_data.write_csv()
    st.download_button(
        label="📥 Télécharger CSV",
        data=csv,
        file_name="artist_data.csv",
        mime="text/csv",
        key="download_csv_btn",
    )


# ============================================================================
# Metrics Overview (léger, pas besoin de fragment)
# ============================================================================

def render_metrics_overview(all_data: pl.DataFrame | None) -> None:
    """Render the metrics overview section."""
    st.markdown("### 📈 Métriques actuelles")
    
    if all_data is None or len(all_data) == 0:
        st.info("Aucune donnée disponible")
        return
    
    latest = all_data.sort("date").tail(1).row(0, named=True)
    
    change_data = {}
    if len(all_data) > 30:
        old_row = all_data.sort("date").row(max(0, len(all_data) - 31), named=True)
        for key in latest:
            if key != "date" and latest[key] is not None and old_row.get(key) is not None:
                if old_row[key] != 0:
                    change_data[key] = ((latest[key] - old_row[key]) / old_row[key]) * 100

    cols = st.columns(4)
    
    metrics_config = [
        ("instagram_followers", "IG Followers", "📸"),
        ("spotify_followers", "Spotify Followers", "🎧"),
        ("spotify_listeners", "Monthly Listeners", "👂"),
        ("spotify_conversion_rate", "Conversion Rate", "🔄"),
    ]
    
    for i, (key, label, icon) in enumerate(metrics_config):
        with cols[i]:
            value = latest.get(key)
            if key == "spotify_conversion_rate" and value is not None:
                formatted = f"{value:.1f}%"
            else:
                formatted = format_number(value)
            
            change = change_data.get(key)
            metric_card(label, formatted, change=change, icon=icon)


# ============================================================================
# Main Page Render
# ============================================================================

def render_artist_page(
    artist: Artist,
    client,  # SoundchartsClient
    cache,   # ArtistDataCache
    on_go_back: Callable[[], None],
) -> None:
    """
    Render the artist detail page.
    
    Args:
        artist: Artist object
        client: Soundcharts API client
        cache: Artist data cache
        on_go_back: Callback when user wants to go back
    """
    # Ensure metadata exists
    cache.ensure_artist_metadata(artist)
    
    # Header with back button (utilise callback, pas de return)
    col1, col2 = st.columns([1, 5])
    
    with col1:
        st.button("← Retour", use_container_width=True, on_click=on_go_back)
    
    with col2:
        st.markdown(f"# {artist.name}")
        
        badges = []
        if artist.country_code:
            badges.append(f"🌍 {artist.country_code}")
        if artist.career_stage:
            badges.append(f"📈 {artist.career_stage.replace('_', ' ').title()}")
        if artist.growth_level:
            badges.append(f"🚀 {artist.growth_level.replace('_', ' ').title()}")
        
        if badges:
            st.caption(" • ".join(badges))

    st.markdown("---")

    # Data loading section with form (évite les reruns sur chaque changement)
    with st.form(key="data_load_form"):
        col1, col2, col3 = st.columns([2, 2, 1])
        
        with col1:
            force_refresh = st.checkbox(
                "Forcer le rafraîchissement",
                help="Ignore le cache et recharge depuis l'API",
            )
        
        with col2:
            lookback_days = st.selectbox(
                "Période historique",
                options=[90, 180, 365, 730],
                index=2,
                format_func=lambda x: f"{x} jours ({x // 30} mois)",
            )
        
        with col3:
            load_submitted = st.form_submit_button(
                "Charger", 
                type="primary", 
                use_container_width=True,
            )

    # Initialize data state
    if "artist_data" not in st.session_state:
        st.session_state.artist_data = {}
    
    cache_key = f"{artist.uuid}_{lookback_days}"
    
    # Load data when form submitted or first visit
    should_load = load_submitted or cache_key not in st.session_state.artist_data
    
    if should_load:
        if force_refresh:
            st.cache_data.clear()
        
        with st.spinner("Chargement des données en parallèle..."):
            try:
                data_result = load_artist_data(
                    uuid=artist.uuid,
                    lookback_days=lookback_days,
                    force_refresh=force_refresh,
                    _cache=cache,
                )
                
                all_data = pl.DataFrame(data_result["all"]) if data_result["all"] else None
                instagram_df = pl.DataFrame(data_result["instagram"]) if data_result["instagram"] else None
                spotify_df = pl.DataFrame(data_result["spotify"]) if data_result["spotify"] else None
                
                st.session_state.artist_data[cache_key] = {
                    "instagram": instagram_df,
                    "spotify": spotify_df,
                    "all": all_data,
                    "lookback_days": lookback_days,
                }
                
                # Reset forecast result when new data is loaded
                st.session_state.forecast_result = None
                
                success_message("Données chargées avec succès !")
                
            except Exception as e:
                logger.error(f"Data load failed: {traceback.format_exc()}")
                error_message("Erreur lors du chargement des données", details=str(e))
                return

    # Get data from session state
    artist_data = st.session_state.artist_data.get(cache_key, {})
    instagram_df = artist_data.get("instagram")
    spotify_df = artist_data.get("spotify")
    all_data = artist_data.get("all")

    if not artist_data:
        st.info("👆 Cliquez sur 'Charger' pour commencer")
        return

    # Data summary
    data_summary_card(instagram_df, spotify_df)
    
    st.markdown("---")

    # Metrics overview
    render_metrics_overview(all_data)

    st.markdown("---")

    # Tabs - chaque tab content est un fragment
    tab1, tab2, tab3 = st.tabs(["📊 Historique", "🔮 Forecast", "📋 Données brutes"])

    with tab1:
        render_historical_tab(instagram_df, spotify_df, all_data)

    with tab2:
        render_forecast_tab(artist, all_data)

    with tab3:
        render_data_tab(all_data)