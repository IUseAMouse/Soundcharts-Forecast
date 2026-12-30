"""Chronos-2 forecasting model with combined uncertainty estimation."""

from datetime import timedelta
from typing import Literal

import numpy as np
import polars as pl
import torch


def get_chronos2_pipeline(device: str = "auto"):
    """
    Load Chronos-2 pipeline with caching.
    
    Chronos-2 is a 120M parameter encoder-only model supporting:
    - Univariate, multivariate, and covariate-informed forecasting
    - Context length up to 8192, prediction length up to 1024
    - Native quantile forecasts
    """
    from chronos import Chronos2Pipeline
    
    pipeline = Chronos2Pipeline.from_pretrained(
        "amazon/chronos-2",
        device_map=device,
        torch_dtype=torch.float32,
    )
    
    return pipeline


class Chronos2Forecaster:
    """
    Zero-shot forecaster using Amazon Chronos-2.
    
    Combines model uncertainty (native quantiles) with data uncertainty
    (bootstrap) for more robust confidence intervals.
    """

    def __init__(
        self,
        context_length: int = 512,
        num_bootstrap_samples: int = 50,
        combine_uncertainties: bool = True,
        random_state: int = 42,
    ):
        self.context_length = context_length
        self.num_bootstrap_samples = num_bootstrap_samples
        self.combine_uncertainties = combine_uncertainties
        self.random_state = random_state
        
        self._pipeline = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        
        np.random.seed(random_state)
        torch.manual_seed(random_state)

    def _ensure_pipeline_loaded(self):
        """Lazy load the Chronos-2 pipeline."""
        if self._pipeline is None:
            self._pipeline = get_chronos2_pipeline(self._device)

    def _resample_daily(self, df: pl.DataFrame, target_column: str) -> pl.DataFrame:
        """Resample data to daily frequency, filling gaps."""
        df_sorted = df.sort("date")
        df_with_data = df_sorted.filter(pl.col(target_column).is_not_null())
        
        if len(df_with_data) == 0:
            raise ValueError(f"No data available for column '{target_column}'")
        
        min_date = df_with_data.select(pl.col("date").min()).item()
        max_date = df_with_data.select(pl.col("date").max()).item()
        
        total_days = (max_date - min_date).days + 1
        data_points = len(df_with_data)
        density = data_points / total_days if total_days > 0 else 0
        
        if density < 0.1:
            raise ValueError(
                f"Data too sparse for '{target_column}': only {data_points} points "
                f"over {total_days} days ({density:.1%} coverage)."
            )
        
        date_range = pl.DataFrame({
            "date": pl.date_range(min_date, max_date, eager=True)
        })
        
        df_daily = date_range.join(
            df_with_data.select(["date", target_column]),
            on="date",
            how="left",
        )
        
        df_daily = df_daily.with_columns(
            pl.col(target_column).interpolate().forward_fill().backward_fill()
        )
        
        return df_daily

    def _predict_with_quantiles(
        self, 
        values: np.ndarray, 
        horizon: int,
        quantile_levels: list[float] = [0.05, 0.25, 0.5, 0.75, 0.95],
    ) -> dict[str, np.ndarray]:
        """
        Generate predictions with native Chronos-2 quantiles.
        
        Returns dict with keys: 'median', 'q5', 'q25', 'q75', 'q95'
        """
        self._ensure_pipeline_loaded()
        
        # Prepare context (use last context_length points)
        if len(values) > self.context_length:
            context = values[-self.context_length:]
        else:
            context = values
        
        # Convert to tensor format expected by Chronos-2
        context_tensor = torch.tensor(context, dtype=torch.float32).unsqueeze(0)
        
        # Generate forecast with quantiles
        # Chronos-2 natively supports quantile forecasts
        forecast = self._pipeline.predict(
            context_tensor,
            prediction_length=horizon,
            num_samples=100,  # Internal samples for quantile estimation
        )
        
        # forecast shape: (1, num_samples, horizon)
        forecast_np = forecast.numpy().squeeze(0)  # (num_samples, horizon)
        
        # Compute quantiles
        result = {
            "median": np.median(forecast_np, axis=0),
            "q5": np.percentile(forecast_np, 5, axis=0),
            "q25": np.percentile(forecast_np, 25, axis=0),
            "q75": np.percentile(forecast_np, 75, axis=0),
            "q95": np.percentile(forecast_np, 95, axis=0),
        }
        
        return result

    def _bootstrap_data_uncertainty(
        self,
        values: np.ndarray,
        horizon: int,
    ) -> dict[str, np.ndarray]:
        """
        Estimate data uncertainty via bootstrap on historical residuals.
        
        Returns additional uncertainty to add to model quantiles.
        """
        n = len(values)
        if n < 30:
            # Not enough data for meaningful bootstrap
            return {"std": np.zeros(horizon)}
        
        # Compute historical volatility at different lags
        residuals = np.diff(values)
        base_std = np.std(residuals)
        
        # Scale uncertainty with horizon (uncertainty grows with time)
        horizon_factor = np.sqrt(np.arange(1, horizon + 1))
        
        # Bootstrap: sample multiple paths
        bootstrap_stds = np.zeros((self.num_bootstrap_samples, horizon))
        
        for i in range(self.num_bootstrap_samples):
            # Sample residuals with replacement
            sampled_residuals = np.random.choice(residuals, size=horizon, replace=True)
            cumulative_noise = np.cumsum(sampled_residuals)
            bootstrap_stds[i] = np.abs(cumulative_noise)
        
        # Estimate additional uncertainty
        data_uncertainty = np.std(bootstrap_stds, axis=0)
        
        return {"std": data_uncertainty}

    def _combine_uncertainties(
        self,
        model_quantiles: dict[str, np.ndarray],
        data_uncertainty: dict[str, np.ndarray],
        blend_factor: float = 0.3,
    ) -> dict[str, np.ndarray]:
        """
        Combine model uncertainty (epistemic) with data uncertainty (aleatoric).
        
        Uses a blend factor to weight the additional data uncertainty.
        """
        data_std = data_uncertainty["std"]
        
        # Expand intervals by data uncertainty
        combined = {
            "median": model_quantiles["median"],
            "q5": model_quantiles["q5"] - blend_factor * data_std,
            "q25": model_quantiles["q25"] - blend_factor * data_std * 0.5,
            "q75": model_quantiles["q75"] + blend_factor * data_std * 0.5,
            "q95": model_quantiles["q95"] + blend_factor * data_std,
        }
        
        return combined

    def forecast(
        self,
        df: pl.DataFrame,
        target_column: str,
        horizon: int = 90,
        num_samples: int = 100,
        use_covariates: bool = False,
    ) -> pl.DataFrame:
        """
        Generate forecast with confidence intervals.
        
        Args:
            df: DataFrame with 'date' column and target column
            target_column: Name of the column to forecast
            horizon: Number of days to forecast (up to 1024)
            num_samples: Number of bootstrap samples for data uncertainty
            use_covariates: Whether to use covariates (future feature)
            
        Returns:
            DataFrame with columns: date, median, q5, q25, q75, q95
        """
        self.num_bootstrap_samples = num_samples
        
        # Validate horizon (Chronos-2 supports up to 1024)
        if horizon > 1024:
            raise ValueError(f"Horizon {horizon} exceeds Chronos-2 max of 1024 days")
        
        # Prepare daily data
        df_daily = self._resample_daily(df, target_column)
        values = df_daily[target_column].to_numpy().astype(np.float64)
        
        min_length = 30
        if len(values) < min_length:
            raise ValueError(
                f"Not enough data. Need at least {min_length} days, got {len(values)}."
            )
        
        # Get model predictions with native quantiles
        model_quantiles = self._predict_with_quantiles(values, horizon)
        
        # Optionally combine with data uncertainty
        if self.combine_uncertainties and self.num_bootstrap_samples > 0:
            data_uncertainty = self._bootstrap_data_uncertainty(values, horizon)
            final_quantiles = self._combine_uncertainties(model_quantiles, data_uncertainty)
        else:
            final_quantiles = model_quantiles
        
        # Generate future dates
        last_date = df_daily.select(pl.col("date").max()).item()
        future_dates = [last_date + timedelta(days=i + 1) for i in range(horizon)]
        
        return pl.DataFrame({
            "date": future_dates,
            "median": final_quantiles["median"],
            "q5": final_quantiles["q5"],
            "q25": final_quantiles["q25"],
            "q75": final_quantiles["q75"],
            "q95": final_quantiles["q95"],
        })


# Keep TTM as fallback option
class TTMForecaster:
    """Legacy TTM forecaster - kept for comparison."""
    
    def __init__(
        self,
        context_length: int = 512,
        prediction_length: int = 96,
        model_path: str = "ibm-granite/granite-timeseries-ttm-r2",
        num_bootstrap_samples: int = 100,
        random_state: int = 42,
    ):
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.model_path = model_path
        self.num_bootstrap_samples = num_bootstrap_samples
        self.random_state = random_state
        
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler()
        
        self._model = None
        self._device = None
        
        np.random.seed(random_state)
        torch.manual_seed(random_state)

    # ... (keep existing TTM implementation as fallback)


def create_forecaster(
    model: Literal["chronos2", "ttm"] = "chronos2",
    preset: Literal["fast", "balanced", "accurate"] = "balanced",
) -> Chronos2Forecaster | TTMForecaster:
    """
    Create a forecaster with preset configuration.
    
    Args:
        model: Which model to use ('chronos2' recommended, 'ttm' legacy)
        preset: Speed/accuracy tradeoff
        
    Returns:
        Configured forecaster instance
    """
    presets = {
        "fast": {"context_length": 256, "num_bootstrap_samples": 0},
        "balanced": {"context_length": 512, "num_bootstrap_samples": 50},
        "accurate": {"context_length": 1024, "num_bootstrap_samples": 100},
    }
    
    config = presets.get(preset, presets["balanced"])
    
    if model == "chronos2":
        return Chronos2Forecaster(**config)
    else:
        return TTMForecaster(
            context_length=config["context_length"],
            num_bootstrap_samples=config["num_bootstrap_samples"],
        )