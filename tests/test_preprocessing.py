"""Tests for the preprocessing module."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from src.forecast.preprocessing import (
    DataPreprocessor,
    fill_missing_values,
    detect_outliers,
)


@pytest.fixture
def sample_dataframe() -> pl.DataFrame:
    """90 consecutive days of three growing metrics."""
    start = date.today() - timedelta(days=90)
    return pl.DataFrame({
        "date": [start + timedelta(days=i) for i in range(90)],
        "instagram_followers": [100000 + i * 100 for i in range(90)],
        "spotify_listeners": [500000 + i * 1000 for i in range(90)],
        "spotify_followers": [50000 + i * 50 for i in range(90)],
    })


@pytest.fixture
def sample_dataframe_with_gaps() -> pl.DataFrame:
    """30 days of which every third is missing."""
    start = date.today() - timedelta(days=30)
    days = [i for i in range(30) if i % 3 != 0]
    return pl.DataFrame({
        "date": [start + timedelta(days=i) for i in days],
        "value": [100000 + i * 100 for i in days],
    })


class TestDataPreprocessor:
    """Tests for DataPreprocessor."""

    def test_resample_daily_fills_gaps(self, sample_dataframe_with_gaps: pl.DataFrame):
        """Test that resampling fills date gaps."""
        preprocessor = DataPreprocessor()
        
        result = preprocessor.resample_daily(sample_dataframe_with_gaps)
        
        # Should have consecutive dates
        dates = result["date"].to_list()
        for i in range(1, len(dates)):
            assert (dates[i] - dates[i-1]).days == 1

    def test_resample_daily_interpolates(self, sample_dataframe_with_gaps: pl.DataFrame):
        """Test that resampling interpolates missing values."""
        preprocessor = DataPreprocessor()
        
        result = preprocessor.resample_daily(sample_dataframe_with_gaps)
        
        # Should have no null values
        null_count = result["value"].null_count()
        assert null_count == 0

    def test_scale_minmax(self, sample_dataframe: pl.DataFrame):
        """Test min-max scaling."""
        preprocessor = DataPreprocessor(scaling_method="minmax")
        
        result = preprocessor.scale(sample_dataframe, columns=["instagram_followers"])
        
        # Values should be between 0 and 1
        min_val = result["instagram_followers"].min()
        max_val = result["instagram_followers"].max()
        
        assert min_val >= 0
        assert max_val <= 1

    def test_scale_standard(self, sample_dataframe: pl.DataFrame):
        """Test standard scaling."""
        preprocessor = DataPreprocessor(scaling_method="standard")
        
        result = preprocessor.scale(sample_dataframe, columns=["instagram_followers"])
        
        # Mean should be close to 0, std close to 1
        mean_val = result["instagram_followers"].mean()
        std_val = result["instagram_followers"].std()
        
        assert abs(mean_val) < 0.01
        assert abs(std_val - 1.0) < 0.01

    def test_inverse_scale(self, sample_dataframe: pl.DataFrame):
        """Test inverse scaling recovers original values."""
        preprocessor = DataPreprocessor(scaling_method="minmax")
        
        original = sample_dataframe["instagram_followers"].to_numpy()
        scaled_df = preprocessor.scale(sample_dataframe, columns=["instagram_followers"])
        scaled = scaled_df["instagram_followers"].to_numpy()
        
        recovered = preprocessor.inverse_scale(scaled, "instagram_followers")
        
        np.testing.assert_array_almost_equal(original, recovered, decimal=5)

    def test_prepare_sequences(self, sample_dataframe: pl.DataFrame):
        """Test sequence preparation."""
        preprocessor = DataPreprocessor()
        
        X, y, cov = preprocessor.prepare_sequences(
            sample_dataframe,
            target_column="instagram_followers",
            sequence_length=10,
            horizon=5,
        )
        
        assert X.shape[1] == 10  # sequence_length
        assert y.shape[1] == 5   # horizon
        assert len(X) == len(y)
        assert len(X) == len(sample_dataframe) - 10 - 5 + 1

    def test_prepare_sequences_with_covariates(self, sample_dataframe: pl.DataFrame):
        """Test sequence preparation with covariates."""
        preprocessor = DataPreprocessor()
        
        X, y, cov = preprocessor.prepare_sequences(
            sample_dataframe,
            target_column="instagram_followers",
            sequence_length=10,
            horizon=5,
            covariate_columns=["spotify_listeners", "spotify_followers"],
        )
        
        assert cov is not None
        assert cov.shape[1] == 10  # sequence_length
        assert cov.shape[2] == 2   # 2 covariates

    def test_train_test_split(self, sample_dataframe: pl.DataFrame):
        """Test train/test split."""
        preprocessor = DataPreprocessor()
        
        train, test = preprocessor.train_test_split(sample_dataframe, test_size=0.2)
        
        assert len(train) + len(test) == len(sample_dataframe)
        assert len(test) == int(len(sample_dataframe) * 0.2)
        
        # Train dates should be before test dates
        train_max = train["date"].max()
        test_min = test["date"].min()
        assert train_max < test_min

    def test_get_future_dates(self):
        """Test future date generation."""
        preprocessor = DataPreprocessor()
        
        last_date = date(2024, 1, 1)
        result = preprocessor.get_future_dates(last_date, horizon=30)
        
        assert len(result) == 30
        assert result["date"].min() == date(2024, 1, 2)
        assert result["date"].max() == date(2024, 1, 31)


class TestFillMissingValues:
    """Tests for fill_missing_values function."""

    def test_fill_interpolate(self):
        """Test interpolation fill."""
        df = pl.DataFrame({
            "date": [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)],
            "value": [100.0, None, 200.0],
        })
        
        result = fill_missing_values(df, strategy="interpolate")
        
        assert result["value"][1] == 150.0

    def test_fill_forward(self):
        """Test forward fill."""
        df = pl.DataFrame({
            "date": [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)],
            "value": [100.0, None, 200.0],
        })
        
        result = fill_missing_values(df, strategy="forward")
        
        assert result["value"][1] == 100.0

    def test_fill_backward(self):
        """Test backward fill."""
        df = pl.DataFrame({
            "date": [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)],
            "value": [100.0, None, 200.0],
        })
        
        result = fill_missing_values(df, strategy="backward")
        
        assert result["value"][1] == 200.0

    def test_fill_mean(self):
        """Test mean fill."""
        df = pl.DataFrame({
            "date": [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)],
            "value": [100.0, None, 200.0],
        })
        
        result = fill_missing_values(df, strategy="mean")
        
        assert result["value"][1] == 150.0


class TestDetectOutliers:
    """Tests for detect_outliers function."""

    def test_detect_zscore_outliers(self):
        """Test Z-score outlier detection."""
        values = [100.0] * 99 + [10000.0]  # One obvious outlier
        df = pl.DataFrame({"value": values})
        
        result = detect_outliers(df, "value", method="zscore", threshold=3.0)
        
        assert "is_outlier" in result.columns
        assert result["is_outlier"][-1]  # Last value should be outlier

    def test_detect_iqr_outliers(self):
        """Test IQR outlier detection."""
        values = [100.0] * 99 + [10000.0]
        df = pl.DataFrame({"value": values})
        
        result = detect_outliers(df, "value", method="iqr", threshold=1.5)
        
        assert "is_outlier" in result.columns
        assert result["is_outlier"][-1]

    def test_no_outliers(self):
        """Test with no outliers."""
        values = list(range(100, 200))  # Linear sequence, no outliers
        df = pl.DataFrame({"value": [float(v) for v in values]})
        
        result = detect_outliers(df, "value", method="zscore", threshold=3.0)
        
        assert result["is_outlier"].sum() == 0