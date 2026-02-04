"""Artist detail routes."""

import traceback
from datetime import datetime
from pathlib import Path

import polars as pl
from fastapi import APIRouter, Form, Query, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

from src.dependencies import CacheDep, ClientDep

router = APIRouter()
templates = Jinja2Templates(directory=Path(__file__).parent.parent / "templates")


def format_number(value: int | float | None) -> str:
    """Format number for display."""
    if value is None:
        return "N/A"
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    elif abs(value) >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:,.0f}"


# Register as Jinja2 filter
templates.env.filters["format_number"] = format_number


@router.get("/{uuid}", response_class=HTMLResponse)
async def artist_page(
    request: Request,
    uuid: str,
    client: ClientDep,
    cache: CacheDep,
):
    """Render artist detail page."""
    try:
        artist = client.get_artist_by_uuid(uuid)
        cache.ensure_artist_metadata(artist)
        
        return templates.TemplateResponse(
            "artist.html",
            {
                "request": request,
                "artist": artist,
                "data_loaded": False,
            },
        )
    except Exception as e:
        return templates.TemplateResponse(
            "error.html",
            {"request": request, "error": str(e), "code": 404},
            status_code=404,
        )


@router.post("/{uuid}/load-data", response_class=HTMLResponse)
async def load_artist_data(
    request: Request,
    uuid: str,
    cache: CacheDep,
    lookback_days: int = Form(365),
    force_refresh: bool = Form(False),
):
    """Load artist data (HTMX partial)."""
    try:
        all_data = cache.get_all_data_by_uuid(
            uuid,
            force_refresh=force_refresh,
            lookback_days=lookback_days,
        )
        instagram_df = cache.get_instagram_data_by_uuid(uuid, lookback_days=lookback_days)
        spotify_df = cache.get_spotify_data_by_uuid(uuid, lookback_days=lookback_days)

        # Compute current metrics
        metrics = {}
        changes = {}
        
        if all_data is not None and len(all_data) > 0:
            latest = all_data.sort("date").tail(1).row(0, named=True)
            metrics = {k: v for k, v in latest.items() if k != "date"}
            
            # Calculate 30-day changes
            if len(all_data) > 30:
                old = all_data.sort("date").row(max(0, len(all_data) - 31), named=True)
                for key in metrics:
                    if metrics[key] and old.get(key) and old[key] != 0:
                        changes[key] = ((metrics[key] - old[key]) / old[key]) * 100

        # Prepare chart data (convert to JSON-serializable format)
        chart_data = {
            "dates": [],
            "instagram_followers": [],
            "spotify_followers": [],
            "spotify_listeners": [],
        }
        
        if all_data is not None and len(all_data) > 0:
            chart_data["dates"] = [
                d.strftime("%Y-%m-%d") for d in all_data["date"].to_list()
            ]
            for col in ["instagram_followers", "spotify_followers", "spotify_listeners"]:
                if col in all_data.columns:
                    chart_data[col] = [
                        v if v is not None else None 
                        for v in all_data[col].to_list()
                    ]

        # Get available metrics for forecasting
        available_metrics = []
        if all_data is not None:
            for col in all_data.columns:
                if col != "date":
                    non_null = all_data.select(pl.col(col).is_not_null().sum()).item()
                    if non_null >= 30:
                        available_metrics.append((col, non_null))
        available_metrics.sort(key=lambda x: x[1], reverse=True)

        return templates.TemplateResponse(
            "partials/artist_data.html",
            {
                "request": request,
                "uuid": uuid,
                "metrics": metrics,
                "changes": changes,
                "chart_data": chart_data,
                "available_metrics": available_metrics,
                "instagram_count": len(instagram_df) if instagram_df is not None else 0,
                "spotify_count": len(spotify_df) if spotify_df is not None else 0,
                "lookback_days": lookback_days,
            },
        )
    except Exception as e:
        return templates.TemplateResponse(
            "partials/error_partial.html",
            {"request": request, "error": str(e), "traceback": traceback.format_exc()},
        )


@router.post("/{uuid}/forecast", response_class=HTMLResponse)
async def generate_forecast(
    request: Request,
    uuid: str,
    cache: CacheDep,
    target_metric: str = Form(...),
    horizon: int = Form(90),
    num_samples: int = Form(100),
    lookback_days: int = Form(365),
):
    """Generate forecast (HTMX partial)."""
    try:
        from src.forecast.chronos2 import Chronos2Forecaster
        
        all_data = cache.get_all_data_by_uuid(uuid, lookback_days=lookback_days)
        
        if all_data is None or len(all_data) == 0:
            return templates.TemplateResponse(
                "partials/error_partial.html",
                {"request": request, "error": "Pas de données disponibles"},
            )

        forecaster = Chronos2Forecaster(num_bootstrap_samples=num_samples)
        forecast_df = forecaster.forecast(
            df=all_data,
            target_column=target_metric,
            horizon=horizon,
            num_samples=num_samples,
        )

        # Prepare historical data for chart
        historical = all_data.select(["date", target_metric]).filter(
            pl.col(target_metric).is_not_null()
        )
        
        # Format for Chart.js
        historical_data = {
            "dates": [d.strftime("%Y-%m-%d") for d in historical["date"].to_list()],
            "values": historical[target_metric].to_list(),
        }
        
        forecast_data = {
            "dates": [d.strftime("%Y-%m-%d") for d in forecast_df["date"].to_list()],
            "median": forecast_df["median"].to_list(),
            "q5": forecast_df["q5"].to_list(),
            "q25": forecast_df["q25"].to_list(),
            "q75": forecast_df["q75"].to_list(),
            "q95": forecast_df["q95"].to_list(),
        }

        # Summary stats
        last_value = historical[target_metric].to_list()[-1]
        final_median = forecast_df["median"].to_list()[-1]
        change_pct = ((final_median - last_value) / last_value) * 100 if last_value else 0

        return templates.TemplateResponse(
            "partials/forecast_result.html",
            {
                "request": request,
                "target_metric": target_metric,
                "horizon": horizon,
                "historical_data": historical_data,
                "forecast_data": forecast_data,
                "last_value": last_value,
                "final_median": final_median,
                "final_q5": forecast_df["q5"].to_list()[-1],
                "final_q95": forecast_df["q95"].to_list()[-1],
                "change_pct": change_pct,
            },
        )
    except Exception as e:
        return templates.TemplateResponse(
            "partials/error_partial.html",
            {"request": request, "error": str(e), "traceback": traceback.format_exc()},
        )


@router.get("/{uuid}/export-csv")
async def export_csv(uuid: str, cache: CacheDep, lookback_days: int = Query(365)):
    """Export artist data as CSV."""
    all_data = cache.get_all_data_by_uuid(uuid, lookback_days=lookback_days)
    
    if all_data is None or len(all_data) == 0:
        return {"error": "No data"}
    
    csv_content = all_data.write_csv()
    
    return StreamingResponse(
        iter([csv_content]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=artist_{uuid}_data.csv"},
    )