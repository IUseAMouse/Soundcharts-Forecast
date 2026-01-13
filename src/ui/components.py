"""Reusable UI components for the Streamlit app."""

from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from src.api.models import Artist, StoredArtistMetadata
from src.ui.styles import COLORS


def _safe_to_pandas(df: pl.DataFrame) -> pd.DataFrame:
    """Convert Polars DataFrame to Pandas with safe date handling."""
    pdf = df.to_pandas()
    
    # Convert any date/datetime columns to Python-native datetimes
    for col in pdf.columns:
        if pd.api.types.is_datetime64_any_dtype(pdf[col]):
            # Convert to Python datetime objects to avoid Timestamp arithmetic issues
            pdf[col] = pd.to_datetime(pdf[col]).dt.to_pydatetime()
    
    return pdf


def format_number(value: int | float | None) -> str:
    """Format a number for display (e.g., 1.2M, 45.3K)."""
    if value is None:
        return "N/A"
    
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    elif abs(value) >= 1_000:
        return f"{value / 1_000:.1f}K"
    else:
        return f"{value:,.0f}"


def format_percentage(value: float | None, decimals: int = 1) -> str:
    """Format a percentage for display."""
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}%"


def metric_card(
    label: str,
    value: str,
    change: float | None = None,
    icon: str = "",
) -> None:
    """
    Render a metric card with optional change indicator.
    """
    delta = f"{change:+.1f}%" if change is not None else None
    st.metric(
        label=f"{icon} {label}",
        value=value,
        delta=delta,
        delta_color="normal",
    )


def artist_card(artist: Artist | StoredArtistMetadata, show_button: bool = True) -> bool:
    """
    Render an artist card.
    """
    name = artist.name
    image_url = artist.image_url
    country = getattr(artist, "country_code", None)
    career_stage = getattr(artist, "career_stage", None)
    
    subtitle_parts = []
    if country:
        subtitle_parts.append(country)
    if career_stage:
        subtitle_parts.append(career_stage.replace("_", " ").title())
    subtitle = " • ".join(subtitle_parts) if subtitle_parts else "Artist"

    col1, col2 = st.columns([1, 4])
    
    with col1:
        if image_url:
            st.image(image_url, width=80)
        else:
            st.markdown(
                """
                <div style="
                    width: 80px;
                    height: 80px;
                    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
                    border-radius: 50%;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    font-size: 2rem;
                ">🎤</div>
                """,
                unsafe_allow_html=True,
            )

    with col2:
        st.markdown(f"### {name}")
        st.caption(subtitle)
        
        if show_button:
            return st.button("Voir les données →", key=f"select_{artist.uuid}", type="primary")
    
    return False


def data_summary_card(
    instagram_df: pl.DataFrame | None,
    spotify_df: pl.DataFrame | None,
) -> None:
    """Render a summary card showing available data."""
    st.markdown("### 📊 Données disponibles")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(
            """
            <div class="platform-badge instagram">
                📸 Instagram
            </div>
            """,
            unsafe_allow_html=True,
        )
        if instagram_df is not None and len(instagram_df) > 0:
            min_date = instagram_df.select(pl.col("date").min()).item()
            max_date = instagram_df.select(pl.col("date").max()).item()
            st.write(f"**{len(instagram_df)}** points de données")
            st.write(f"Du {min_date} au {max_date}")
            
            latest = instagram_df.sort("date").tail(1).row(0, named=True)
            if latest.get("instagram_followers"):
                st.write(f"Followers: **{format_number(latest['instagram_followers'])}**")
        else:
            st.write("Aucune donnée")

    with col2:
        st.markdown(
            """
            <div class="platform-badge spotify">
                🎧 Spotify
            </div>
            """,
            unsafe_allow_html=True,
        )
        if spotify_df is not None and len(spotify_df) > 0:
            min_date = spotify_df.select(pl.col("date").min()).item()
            max_date = spotify_df.select(pl.col("date").max()).item()
            st.write(f"**{len(spotify_df)}** points de données")
            st.write(f"Du {min_date} au {max_date}")
            
            latest = spotify_df.sort("date").tail(1).row(0, named=True)
            if latest.get("spotify_listeners"):
                st.write(f"Listeners: **{format_number(latest['spotify_listeners'])}**")
        else:
            st.write("Aucune donnée")


def metrics_chart(
    df: pl.DataFrame,
    metrics: list[str],
    title: str = "Évolution des métriques",
    height: int = 400,
) -> None:
    """Render a multi-line chart for metrics over time."""
    if df is None or len(df) == 0:
        st.info("Aucune donnée à afficher")
        return

    pdf = _safe_to_pandas(df)

    fig = go.Figure()

    for i, metric in enumerate(metrics):
        if metric not in pdf.columns:
            continue
            
        display_name = (
            metric
            .replace("instagram_", "IG ")
            .replace("spotify_", "Spotify ")
            .replace("_", " ")
            .title()
        )
        
        color = COLORS["chart"][i % len(COLORS["chart"])]
        
        fig.add_trace(
            go.Scatter(
                x=pdf["date"],
                y=pdf[metric],
                name=display_name,
                line=dict(color=color, width=2),
                mode="lines",
                hovertemplate=f"{display_name}: %{{y:,.0f}}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color=COLORS["text"])),
        plot_bgcolor=COLORS["surface"],
        paper_bgcolor=COLORS["background"],
        font=dict(color=COLORS["text"]),
        height=height,
        margin=dict(l=20, r=20, t=60, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor=COLORS["surface_light"],
            linecolor=COLORS["surface_light"],
        ),
        yaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor=COLORS["surface_light"],
            linecolor=COLORS["surface_light"],
        ),
        hovermode="x unified",
    )

    st.plotly_chart(fig, use_container_width=True)


def forecast_chart(
    historical_df: pl.DataFrame,
    forecast_df: pl.DataFrame,
    metric: str,
    title: str = "Forecast",
    height: int = 500,
) -> None:
    """Render a forecast chart with confidence intervals."""
    hist_pdf = _safe_to_pandas(historical_df)
    fc_pdf = _safe_to_pandas(forecast_df)

    fig = go.Figure()

    # Get dates as lists (Python datetime objects)
    fc_dates = list(fc_pdf["date"])
    fc_dates_rev = fc_dates[::-1]

    # 5-95% confidence band
    fig.add_trace(
        go.Scatter(
            x=fc_dates + fc_dates_rev,
            y=list(fc_pdf["q95"]) + list(fc_pdf["q5"][::-1]),
            fill="toself",
            fillcolor=COLORS["forecast_bands"]["q5_95"],
            line=dict(color="rgba(0,0,0,0)"),
            name="90% CI",
            showlegend=True,
            hoverinfo="skip",
        )
    )

    # 25-75% confidence band
    fig.add_trace(
        go.Scatter(
            x=fc_dates + fc_dates_rev,
            y=list(fc_pdf["q75"]) + list(fc_pdf["q25"][::-1]),
            fill="toself",
            fillcolor=COLORS["forecast_bands"]["q25_75"],
            line=dict(color="rgba(0,0,0,0)"),
            name="50% CI",
            showlegend=True,
            hoverinfo="skip",
        )
    )

    # Historical line
    fig.add_trace(
        go.Scatter(
            x=hist_pdf["date"],
            y=hist_pdf[metric],
            name="Historique",
            line=dict(color=COLORS["text"], width=2),
            mode="lines",
            hovertemplate="%{y:,.0f}<extra>Historique</extra>",
        )
    )

    # Forecast median line
    fig.add_trace(
        go.Scatter(
            x=fc_pdf["date"],
            y=fc_pdf["median"],
            name="Prédiction (médiane)",
            line=dict(color=COLORS["forecast_bands"]["median"], width=3),
            mode="lines",
            hovertemplate="%{y:,.0f}<extra>Prédiction</extra>",
        )
    )

    # Add vertical line at forecast start using shape + annotation separately
    if len(hist_pdf) > 0:
        last_hist_date = hist_pdf["date"].iloc[-1]
        
        # Add vertical line as a shape
        fig.add_shape(
            type="line",
            x0=last_hist_date,
            x1=last_hist_date,
            y0=0,
            y1=1,
            yref="paper",
            line=dict(
                color=COLORS["text_muted"],
                width=2,
                dash="dash",
            ),
        )
        
        # Add annotation separately
        fig.add_annotation(
            x=last_hist_date,
            y=1,
            yref="paper",
            text="Début prédiction",
            showarrow=False,
            yanchor="bottom",
            font=dict(color=COLORS["text_muted"]),
        )

    display_name = (
        metric
        .replace("instagram_", "Instagram ")
        .replace("spotify_", "Spotify ")
        .replace("_", " ")
        .title()
    )

    fig.update_layout(
        title=dict(text=f"{title} - {display_name}", font=dict(size=18, color=COLORS["text"])),
        plot_bgcolor=COLORS["surface"],
        paper_bgcolor=COLORS["background"],
        font=dict(color=COLORS["text"]),
        height=height,
        margin=dict(l=20, r=20, t=60, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            title="Date",
            showgrid=True,
            gridwidth=1,
            gridcolor=COLORS["surface_light"],
            linecolor=COLORS["surface_light"],
        ),
        yaxis=dict(
            title=display_name,
            showgrid=True,
            gridwidth=1,
            gridcolor=COLORS["surface_light"],
            linecolor=COLORS["surface_light"],
        ),
        hovermode="x unified",
    )

    st.plotly_chart(fig, use_container_width=True)


def loading_spinner(message: str = "Chargement..."):
    """Context manager for a loading spinner."""
    return st.spinner(message)


def error_message(message: str, details: str | None = None) -> None:
    """Display an error message."""
    st.error(f"❌ {message}")
    if details:
        with st.expander("Détails de l'erreur"):
            st.code(details)


def success_message(message: str) -> None:
    """Display a success message."""
    st.success(f"✅ {message}")


def info_message(message: str) -> None:
    """Display an info message."""
    st.info(f"ℹ️ {message}")