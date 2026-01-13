"""Granite TTM R2 forecasting model for zero-shot time series forecasting."""

from datetime import timedelta
from typing import Literal

import numpy as np
import pandas as pd
import polars as pl
import torch
from sklearn.preprocessing import StandardScaler

from tsfm_public.toolkit.get_model import get_model


class TTMForecaster:
    """
    Zero-shot forecaster using IBM Granite TTM R2.
    
    TTM (Tiny Time Mixers) is a compact pre-trained model for time series
    forecasting that achieves state-of-the-art zero-shot performance without
    requiring training on the target data.
    
    Since TTM provides point forecasts only, confidence intervals are estimated
    using a residual-based bootstrap approach on historical data.
    """

    def __init__(
        self,
        context_length: int = 512,
        prediction_length: int = 96,
        model_path: str = "ibm-granite/granite-timeseries-ttm-r2",
        use_frequency_tuning: bool = True,
        num_bootstrap_samples: int = 100,
        random_state: int = 42,
    ):
        """
        Initialize the TTM forecaster.

        Args:
            context_length: Number of historical points to use (512, 1024, or 1536)
            prediction_length: Forecast horizon (up to 720 for TTM R2)
            model_path: HuggingFace model path
            use_frequency_tuning: Whether to use frequency prefix tuning
            num_bootstrap_samples: Number of bootstrap samples for confidence intervals
            random_state: Random seed for reproducibility
        """
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.model_path = model_path
        self.use_frequency_tuning = use_frequency_tuning
        self.num_bootstrap_samples = num_bootstrap_samples
        self.random_state = random_state
        
        self.model = None
        self.scaler = StandardScaler()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Set random seed
        np.random.seed(random_state)
        torch.manual_seed(random_state)

    def _load_model(self, actual_prediction_length: int):
        """Load the TTM model with appropriate configuration."""
        # TTM R2 supports prediction lengths up to 720
        # The model will automatically select the best variant
        self.model = get_model(
            model_path=self.model_path,
            context_length=self.context_length,
            prediction_length=min(actual_prediction_length, 720),
            freq_prefix_tuning=self.use_frequency_tuning,
            freq="D",  # Daily frequency
        )
        self.model = self.model.to(self.device)
        self.model.eval()

    def _resample_daily(self, df: pl.DataFrame, target_column: str) -> pl.DataFrame:
        """
        Resample data to daily frequency, filling gaps.
        
        Only considers the date range where the target column has actual data.
        """
        df_sorted = df.sort("date")
        
        # Filter to rows where we actually have data for this column
        df_with_data = df_sorted.filter(pl.col(target_column).is_not_null())
        
        if len(df_with_data) == 0:
            raise ValueError(f"No data available for column '{target_column}'")
        
        # Get date range only where we have actual data
        min_date = df_with_data.select(pl.col("date").min()).item()
        max_date = df_with_data.select(pl.col("date").max()).item()
        
        # Check data density
        total_days = (max_date - min_date).days + 1
        data_points = len(df_with_data)
        density = data_points / total_days if total_days > 0 else 0
        
        if density < 0.1:
            raise ValueError(
                f"Data too sparse for '{target_column}': only {data_points} points "
                f"over {total_days} days ({density:.1%} coverage). "
                f"Need at least 10% data density for reliable forecasting."
            )
        
        # Create complete date range
        date_range = pl.DataFrame({
            "date": pl.date_range(min_date, max_date, eager=True)
        })
        
        # Join with actual data
        df_daily = date_range.join(
            df_with_data.select(["date", target_column]),
            on="date",
            how="left",
        )
        
        # Interpolate gaps
        df_daily = df_daily.with_columns(
            pl.col(target_column).interpolate()
        )
        
        # Fill any remaining nulls at edges
        df_daily = df_daily.with_columns(
            pl.col(target_column).forward_fill().backward_fill()
        )
        
        # Final validation
        null_count = df_daily.select(pl.col(target_column).is_null().sum()).item()
        if null_count > 0:
            raise ValueError(
                f"Failed to fill all missing values for '{target_column}'. "
                f"{null_count} nulls remain."
            )
        
        return df_daily

    def _prepare_input(self, values: np.ndarray) -> torch.Tensor:
        """Prepare input tensor for TTM model."""
        # TTM expects input shape: (batch_size, context_length, num_channels)
        # Scale the values
        values_scaled = self.scaler.fit_transform(values.reshape(-1, 1)).flatten()
        
        # Take the last context_length points
        if len(values_scaled) >= self.context_length:
            context = values_scaled[-self.context_length:]
        else:
            # Pad with the first value if not enough data
            padding = np.full(
                self.context_length - len(values_scaled), 
                values_scaled[0]
            )
            context = np.concatenate([padding, values_scaled])
        
        # Reshape for model: (1, context_length, 1)
        input_tensor = torch.tensor(
            context.reshape(1, -1, 1), 
            dtype=torch.float32,
            device=self.device
        )
        
        return input_tensor

    def _predict_chunk(self, input_tensor: torch.Tensor) -> np.ndarray:
        """Run prediction on a single chunk."""
        batch_size = input_tensor.shape[0]
        
        freq_token = torch.full(
            (batch_size,), 8, dtype=torch.long, device=input_tensor.device
        )
        
        with torch.no_grad():
            output = self.model(input_tensor, freq_token=freq_token)
        
        predictions = output.prediction_outputs.cpu().numpy()
        # Output shape: (batch_size, prediction_length, num_channels)
        # Pour univarié avec batch_size=1: (1, prediction_length, 1)
        # On extrait -> (prediction_length,)
        return predictions[0, :, 0]

    def _generate_forecast(
        self, 
        values: np.ndarray, 
        horizon: int
    ) -> np.ndarray:
        """
        Generate forecast using autoregressive approach for long horizons.
        
        TTM R2 supports up to 720 steps, so we may need multiple passes
        for very long horizons.
        """
        predictions = []
        current_values = values.copy()
        remaining_steps = horizon
        
        while remaining_steps > 0:
            # Prepare input
            input_tensor = self._prepare_input(current_values)
            
            # Predict
            chunk_predictions = self._predict_chunk(input_tensor)
            
            # Take only what we need
            steps_to_take = min(len(chunk_predictions), remaining_steps)
            predictions.append(chunk_predictions[:steps_to_take])
            
            # Update for next iteration
            current_values = np.concatenate([
                current_values, 
                chunk_predictions[:steps_to_take]
            ])
            remaining_steps -= steps_to_take
        
        # Concatenate all predictions and inverse scale
        all_predictions_scaled = np.concatenate(predictions)
        all_predictions = self.scaler.inverse_transform(
            all_predictions_scaled.reshape(-1, 1)
        ).flatten()
        
        return all_predictions

    def _estimate_confidence_intervals(
        self,
        values: np.ndarray,
        point_forecast: np.ndarray,
        horizon: int,
    ) -> dict[str, np.ndarray]:
        """
        Estimate confidence intervals using residual bootstrap.
        
        This approach:
        1. Computes in-sample forecast errors
        2. Bootstraps these residuals to generate prediction intervals
        3. Scales uncertainty based on forecast horizon
        """
        n = len(values)
        
        # Generate in-sample predictions to estimate residuals
        # Use rolling window approach
        min_context = min(self.context_length, n - self.prediction_length)
        
        if min_context < 30:
            # Not enough data for proper residual estimation
            # Use simple heuristic based on historical volatility
            std = np.std(np.diff(values))
            horizon_factor = np.sqrt(np.arange(1, horizon + 1))
            
            samples = np.zeros((self.num_bootstrap_samples, horizon))
            for i in range(self.num_bootstrap_samples):
                noise = np.random.normal(0, std * horizon_factor)
                samples[i] = point_forecast + noise
        else:
            # Compute in-sample residuals using sliding window
            residuals = []
            step_size = max(1, (n - min_context - self.prediction_length) // 10)
            
            for start in range(0, n - min_context - 1, step_size):
                end = start + min_context
                if end + 1 > n:
                    break
                    
                # Get historical values up to 'end'
                historical = values[:end]
                actual_next = values[end:min(end + self.prediction_length, n)]
                
                if len(actual_next) == 0:
                    continue
                
                # Make prediction
                try:
                    input_tensor = self._prepare_input(historical)
                    pred = self._predict_chunk(input_tensor)
                    pred_unscaled = self.scaler.inverse_transform(
                        pred.reshape(-1, 1)
                    ).flatten()
                    
                    # Compute residuals
                    for i, (p, a) in enumerate(zip(pred_unscaled, actual_next)):
                        if i < len(residuals):
                            residuals[i].append(a - p)
                        else:
                            residuals.append([a - p])
                except Exception:
                    continue
            
            if not residuals:
                # Fallback to simple method
                std = np.std(np.diff(values))
                horizon_factor = np.sqrt(np.arange(1, horizon + 1))
                samples = np.zeros((self.num_bootstrap_samples, horizon))
                for i in range(self.num_bootstrap_samples):
                    noise = np.random.normal(0, std * horizon_factor)
                    samples[i] = point_forecast + noise
            else:
                # Bootstrap residuals
                samples = np.zeros((self.num_bootstrap_samples, horizon))
                
                for i in range(self.num_bootstrap_samples):
                    for h in range(horizon):
                        # Use residuals from the closest horizon we have
                        res_idx = min(h, len(residuals) - 1)
                        if residuals[res_idx]:
                            # Sample a residual with replacement
                            sampled_residual = np.random.choice(residuals[res_idx])
                            # Scale by horizon (uncertainty grows with time)
                            scale_factor = np.sqrt((h + 1) / (res_idx + 1))
                            samples[i, h] = point_forecast[h] + sampled_residual * scale_factor
                        else:
                            samples[i, h] = point_forecast[h]
        
        # Compute quantiles
        return {
            "q5": np.percentile(samples, 5, axis=0),
            "q25": np.percentile(samples, 25, axis=0),
            "q75": np.percentile(samples, 75, axis=0),
            "q95": np.percentile(samples, 95, axis=0),
        }

    def forecast(
        self,
        df: pl.DataFrame,
        target_column: str,
        horizon: int = 90,
        num_samples: int = 100,  # Kept for API compatibility
        use_covariates: bool = False,  # Not yet implemented
    ) -> pl.DataFrame:
        """
        Generate forecast with confidence intervals.

        Args:
            df: Historical data with 'date' column
            target_column: Column to forecast
            horizon: Number of days to forecast
            num_samples: Number of bootstrap samples (for CI estimation)
            use_covariates: Currently not implemented

        Returns:
            DataFrame with date, median, q5, q25, q75, q95 columns
        """
        # Update bootstrap samples if specified
        self.num_bootstrap_samples = num_samples
        
        # Resample to daily
        df_daily = self._resample_daily(df, target_column)
        values = df_daily[target_column].to_numpy().astype(np.float64)
        
        # Validate length
        min_length = 30  # TTM can work with shorter contexts
        if len(values) < min_length:
            raise ValueError(
                f"Not enough data for forecasting. Need at least {min_length} days, "
                f"got {len(values)}. Try selecting a metric with more historical data."
            )
        
        # Adjust context length if we have limited data
        actual_context = min(self.context_length, len(values))
        if actual_context < self.context_length:
            self.context_length = actual_context
        
        # Load model with appropriate prediction length
        chunk_size = min(horizon, 96)  # Use 96 as default chunk for efficiency
        self._load_model(chunk_size)
        
        # Generate point forecast
        point_forecast = self._generate_forecast(values, horizon)
        
        # Estimate confidence intervals
        intervals = self._estimate_confidence_intervals(
            values, point_forecast, horizon
        )
        
        # Generate forecast dates
        last_date = df_daily.select(pl.col("date").max()).item()
        future_dates = [last_date + timedelta(days=i + 1) for i in range(horizon)]
        
        forecast_df = pl.DataFrame({
            "date": future_dates,
            "median": point_forecast,
            "q5": intervals["q5"],
            "q25": intervals["q25"],
            "q75": intervals["q75"],
            "q95": intervals["q95"],
        })
        
        return forecast_df


class TTMForecasterFast(TTMForecaster):
    """
    Fast variant with smaller context for quicker inference.
    """

    def __init__(self, **kwargs):
        kwargs.setdefault("context_length", 512)
        kwargs.setdefault("prediction_length", 96)
        kwargs.setdefault("num_bootstrap_samples", 50)
        super().__init__(**kwargs)


class TTMForecasterAccurate(TTMForecaster):
    """
    More accurate variant with larger context and more bootstrap samples.
    """

    def __init__(self, **kwargs):
        kwargs.setdefault("context_length", 1024)
        kwargs.setdefault("prediction_length", 96)
        kwargs.setdefault("num_bootstrap_samples", 200)
        super().__init__(**kwargs)


def create_forecaster(
    preset: Literal["fast", "balanced", "accurate"] = "balanced",
    use_covariates: bool = False,  # Kept for API compatibility
) -> TTMForecaster:
    """
    Create a forecaster with preset configuration.

    Args:
        preset: Configuration preset
            - "fast": Smaller context, fewer bootstrap samples
            - "balanced": Default settings
            - "accurate": Larger context, more bootstrap samples
        use_covariates: Not implemented (kept for API compatibility)

    Returns:
        Configured TTMForecaster
    """
    presets = {
        "fast": {
            "context_length": 512,
            "prediction_length": 96,
            "num_bootstrap_samples": 50,
        },
        "balanced": {
            "context_length": 512,
            "prediction_length": 96,
            "num_bootstrap_samples": 100,
        },
        "accurate": {
            "context_length": 1024,
            "prediction_length": 96,
            "num_bootstrap_samples": 200,
        },
    }
    
    config = presets.get(preset, presets["balanced"])
    return TTMForecaster(**config)


# Backward compatibility aliases
NBEATSForecaster = TTMForecaster
NBEATSForecasterWithCovariates = TTMForecaster