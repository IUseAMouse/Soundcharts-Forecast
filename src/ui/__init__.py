"""UI components and pages for Streamlit app."""

from src.ui.components import (
    artist_card,
    data_summary_card,
    forecast_chart,
    metric_card,
    metrics_chart,
)
from src.ui.styles import apply_custom_css, COLORS

__all__ = [
    "apply_custom_css",
    "artist_card",
    "data_summary_card",
    "forecast_chart",
    "metric_card",
    "metrics_chart",
    "COLORS",
]