"""The Jinja environment shared by every route."""

from pathlib import Path

from fastapi.templating import Jinja2Templates

from src.data.sources import metric_label
from src.dependencies import is_authenticated


def format_number(value: int | float | None) -> str:
    """Format number for display."""
    if value is None:
        return "N/A"
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:.0f}" if float(value).is_integer() or abs(value) >= 100 else f"{value:.1f}"


templates = Jinja2Templates(directory=Path(__file__).parent / "templates")
templates.env.filters["format_number"] = format_number
templates.env.filters["metric_label"] = metric_label
templates.env.filters["date_fr"] = lambda day: day.strftime("%d/%m/%Y")
templates.env.filters["chart_fields"] = lambda metric: {k: metric[k] for k in ("column", "label", "dates", "values")}
templates.env.globals["is_authenticated"] = is_authenticated
