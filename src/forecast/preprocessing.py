"""Data preprocessing for time series forecasting."""

from datetime import date, datetime, timedelta
from typing import Literal

import numpy as np
import polars as pl


def _to_python_date(value) -> date:
    """Convert various date types to Python date."""
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    # Handle pandas Timestamp, numpy datetime64, etc.
    # Use string conversion to avoid pandas arithmetic issues
    if hasattr(value, 'strftime'):
        date_str = value.strftime('%Y-%m-%d')
        return datetime.strptime(date_str, '%Y-%m-%d').date()
    # Last resort: parse ISO format string
    return datetime.fromisoformat(str(value)[:10]).date()


class DataPreprocessor:
    """
    Preprocessor for time series data.
    
    Handles:
    - Resampling to daily frequency
    - Linear interpolation for missing values
    - Scaling (min-max or standard)
    - Train/test splitting
    """

    def __init__(
        self,
        scaling_method: Literal["minmax", "standard", "none"] = "minmax",
    ):
        """
        Initialize the preprocessor.

        Args:
            scaling_method: Scaling method to use
        """
        self.scaling_method = scaling_method
        self._scalers: dict[str, dict] = {}

    def resample_daily(
        self,
        df: pl.DataFrame,
        date_column: str = "date",
        method: Literal["linear", "forward", "backward"] = "linear",
    ) -> pl.DataFrame:
        """
        Resample data to daily frequency with interpolation.

        Args:
            df: Input DataFrame with date column
            date_column: Name of the date column
            method: Interpolation method

        Returns:
            DataFrame with daily frequency
        """
        if df is None or len(df) == 0:
            return df

        # Ensure date column is date type
        df = df.with_columns(pl.col(date_column).cast(pl.Date))

        # Get date range and convert to Python date
        min_date = _to_python_date(df.select(pl.col(date_column).min()).item())
        max_date = _to_python_date(df.select(pl.col(date_column).max()).item())

        # Create complete date range
        date_range = pl.DataFrame({
            date_column: pl.date_range(min_date, max_date, "1d", eager=True)
        })

        # Join with original data
        df_resampled = date_range.join(df, on=date_column, how="left")

        # Get numeric columns for interpolation
        numeric_cols = [
            col for col in df.columns
            if col != date_column and df[col].dtype in [pl.Float64, pl.Int64, pl.Float32, pl.Int32]
        ]

        # Interpolate each numeric column
        for col in numeric_cols:
            df_resampled = self._interpolate_column(df_resampled, col, method)

        return df_resampled.sort(date_column)

    def _interpolate_column(
        self,
        df: pl.DataFrame,
        column: str,
        method: str,
    ) -> pl.DataFrame:
        """
        Interpolate missing values in a column.

        Args:
            df: DataFrame
            column: Column to interpolate
            method: Interpolation method

        Returns:
            DataFrame with interpolated column
        """
        if method == "linear":
            return df.with_columns(
                pl.col(column).interpolate().alias(column)
            )
        elif method == "forward":
            return df.with_columns(
                pl.col(column).forward_fill().alias(column)
            )
        elif method == "backward":
            return df.with_columns(
                pl.col(column).backward_fill().alias(column)
            )
        else:
            return df

    def scale(
        self,
        df: pl.DataFrame,
        columns: list[str] | None = None,
        fit: bool = True,
    ) -> pl.DataFrame:
        """
        Scale numeric columns.

        Args:
            df: Input DataFrame
            columns: Columns to scale (None = all numeric)
            fit: Whether to fit the scaler (True) or use existing params (False)

        Returns:
            Scaled DataFrame
        """
        if self.scaling_method == "none":
            return df

        if columns is None:
            columns = [
                col for col in df.columns
                if col != "date" and df[col].dtype in [pl.Float64, pl.Int64, pl.Float32, pl.Int32]
            ]

        df_scaled = df.clone()

        for col in columns:
            if fit:
                if self.scaling_method == "minmax":
                    min_val = df[col].min()
                    max_val = df[col].max()
                    self._scalers[col] = {"min": min_val, "max": max_val, "method": "minmax"}
                elif self.scaling_method == "standard":
                    mean_val = df[col].mean()
                    std_val = df[col].std()
                    self._scalers[col] = {"mean": mean_val, "std": std_val, "method": "standard"}

            if col in self._scalers:
                scaler = self._scalers[col]
                if scaler["method"] == "minmax":
                    range_val = scaler["max"] - scaler["min"]
                    if range_val > 0:
                        df_scaled = df_scaled.with_columns(
                            ((pl.col(col) - scaler["min"]) / range_val).alias(col)
                        )
                elif scaler["method"] == "standard":
                    if scaler["std"] > 0:
                        df_scaled = df_scaled.with_columns(
                            ((pl.col(col) - scaler["mean"]) / scaler["std"]).alias(col)
                        )

        return df_scaled

    def inverse_scale(
        self,
        values: np.ndarray,
        column: str,
    ) -> np.ndarray:
        """
        Inverse scale values back to original range.

        Args:
            values: Scaled values
            column: Column name (to get scaler params)

        Returns:
            Original scale values
        """
        if self.scaling_method == "none" or column not in self._scalers:
            return values

        scaler = self._scalers[column]

        if scaler["method"] == "minmax":
            range_val = scaler["max"] - scaler["min"]
            return values * range_val + scaler["min"]
        elif scaler["method"] == "standard":
            return values * scaler["std"] + scaler["mean"]

        return values

    def prepare_sequences(
        self,
        df: pl.DataFrame,
        target_column: str,
        sequence_length: int = 60,
        horizon: int = 30,
        covariate_columns: list[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """
        Prepare sequences for time series model.

        Args:
            df: Input DataFrame (must have 'date' column)
            target_column: Column to predict
            sequence_length: Number of past steps to use
            horizon: Number of future steps to predict
            covariate_columns: Additional columns to use as covariates

        Returns:
            Tuple of (X, y, covariates) arrays
        """
        df = df.sort("date")
        target = df[target_column].to_numpy()

        covariates = None
        if covariate_columns:
            valid_covariates = [c for c in covariate_columns if c in df.columns and c != target_column]
            if valid_covariates:
                covariates = df.select(valid_covariates).to_numpy()

        X_list = []
        y_list = []
        cov_list = []

        for i in range(len(target) - sequence_length - horizon + 1):
            X_list.append(target[i:i + sequence_length])
            y_list.append(target[i + sequence_length:i + sequence_length + horizon])
            if covariates is not None:
                cov_list.append(covariates[i:i + sequence_length])

        X = np.array(X_list)
        y = np.array(y_list)
        cov_array = np.array(cov_list) if cov_list else None

        return X, y, cov_array

    def train_test_split(
        self,
        df: pl.DataFrame,
        test_size: float = 0.2,
        date_column: str = "date",
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """
        Split data into train and test sets (time-based).

        Args:
            df: Input DataFrame
            test_size: Fraction of data for test set
            date_column: Date column name

        Returns:
            Tuple of (train_df, test_df)
        """
        df = df.sort(date_column)
        n = len(df)
        split_idx = int(n * (1 - test_size))

        train_df = df.head(split_idx)
        test_df = df.tail(n - split_idx)

        return train_df, test_df

    def get_future_dates(
        self,
        last_date: date,
        horizon: int,
    ) -> pl.DataFrame:
        """
        Generate future dates for forecasting.

        Args:
            last_date: Last date in the historical data
            horizon: Number of days to forecast

        Returns:
            DataFrame with future dates
        """
        # Convert to Python date to avoid pandas Timestamp arithmetic issues
        last_date = _to_python_date(last_date)
        
        start_date = last_date + timedelta(days=1)
        end_date = last_date + timedelta(days=horizon)
        
        return pl.DataFrame({
            "date": pl.date_range(start_date, end_date, interval="1d", eager=True)
        })


def fill_missing_values(
    df: pl.DataFrame,
    columns: list[str] | None = None,
    strategy: Literal["interpolate", "forward", "backward", "mean", "zero"] = "interpolate",
) -> pl.DataFrame:
    """
    Fill missing values in DataFrame.

    Args:
        df: Input DataFrame
        columns: Columns to fill (None = all numeric)
        strategy: Fill strategy

    Returns:
        DataFrame with filled values
    """
    if columns is None:
        columns = [
            col for col in df.columns
            if col != "date" and df[col].dtype in [pl.Float64, pl.Int64, pl.Float32, pl.Int32]
        ]

    df_filled = df.clone()

    for col in columns:
        if col not in df.columns:
            continue

        if strategy == "interpolate":
            df_filled = df_filled.with_columns(pl.col(col).interpolate().alias(col))
        elif strategy == "forward":
            df_filled = df_filled.with_columns(pl.col(col).forward_fill().alias(col))
        elif strategy == "backward":
            df_filled = df_filled.with_columns(pl.col(col).backward_fill().alias(col))
        elif strategy == "mean":
            mean_val = df[col].mean()
            df_filled = df_filled.with_columns(pl.col(col).fill_null(mean_val).alias(col))
        elif strategy == "zero":
            df_filled = df_filled.with_columns(pl.col(col).fill_null(0).alias(col))

    return df_filled


def detect_outliers(
    df: pl.DataFrame,
    column: str,
    method: Literal["zscore", "iqr"] = "zscore",
    threshold: float = 3.0,
) -> pl.DataFrame:
    """
    Detect outliers in a column.

    Args:
        df: Input DataFrame
        column: Column to check
        method: Detection method
        threshold: Threshold for detection

    Returns:
        DataFrame with 'is_outlier' column added
    """
    if method == "zscore":
        mean_val = df[column].mean()
        std_val = df[column].std()
        
        if std_val > 0:
            df = df.with_columns(
                (((pl.col(column) - mean_val) / std_val).abs() > threshold).alias("is_outlier")
            )
        else:
            df = df.with_columns(pl.lit(False).alias("is_outlier"))
            
    elif method == "iqr":
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - threshold * iqr
        upper = q3 + threshold * iqr
        
        df = df.with_columns(
            ((pl.col(column) < lower) | (pl.col(column) > upper)).alias("is_outlier")
        )

    return df