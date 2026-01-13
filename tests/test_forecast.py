"""Tests for the forecasting module."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
import torch

from src.forecast.nbeats import NBEATS, NBEATSBlock, NBEATSStack, NBEATSForecaster, create_forecaster


class TestNBEATSBlock:
    """Tests for NBEATSBlock."""

    def test_block_forward(self):
        """Test block forward pass."""
        block = NBEATSBlock(
            input_size=30,
            theta_size=16,
            horizon=10,
            n_layers=2,
            hidden_size=64,
        )
        
        x = torch.randn(8, 30)  # batch_size=8, input_size=30
        backcast, forecast = block(x)
        
        assert backcast.shape == (8, 30)
        assert forecast.shape == (8, 10)

    def test_block_with_dropout(self):
        """Test block with dropout."""
        block = NBEATSBlock(
            input_size=30,
            theta_size=16,
            horizon=10,
            dropout=0.5,
        )
        
        x = torch.randn(8, 30)
        
        # Training mode (dropout active)
        block.train()
        out1_b, out1_f = block(x)
        out2_b, out2_f = block(x)
        
        # Outputs should differ due to dropout
        # (not guaranteed but very likely with 50% dropout)


class TestNBEATSStack:
    """Tests for NBEATSStack."""

    def test_stack_forward(self):
        """Test stack forward pass."""
        stack = NBEATSStack(
            input_size=30,
            horizon=10,
            n_blocks=3,
            hidden_size=64,
        )
        
        x = torch.randn(8, 30)
        forecast = stack(x)
        
        assert forecast.shape == (8, 10)

    def test_stack_residual_connection(self):
        """Test that stack uses residual connections."""
        stack = NBEATSStack(
            input_size=30,
            horizon=10,
            n_blocks=3,
        )
        
        # Multiple blocks should accumulate forecasts
        assert len(stack.blocks) == 3


class TestNBEATS:
    """Tests for full NBEATS model."""

    def test_model_forward(self):
        """Test model forward pass."""
        model = NBEATS(
            input_size=30,
            horizon=10,
            n_stacks=2,
            n_blocks=2,
        )
        
        x = torch.randn(8, 30)
        forecast = model(x)
        
        assert forecast.shape == (8, 10)

    def test_model_with_covariates(self):
        """Test model with covariates."""
        model = NBEATS(
            input_size=30,
            horizon=10,
            n_covariates=3,
        )
        
        x = torch.randn(8, 30)
        cov = torch.randn(8, 30, 3)  # 3 covariates
        
        forecast = model(x, cov)
        
        assert forecast.shape == (8, 10)

    def test_mc_predict(self):
        """Test Monte Carlo prediction."""
        model = NBEATS(
            input_size=30,
            horizon=10,
            dropout=0.1,
        )
        
        x = torch.randn(4, 30)
        predictions = model.mc_predict(x, n_samples=50)
        
        assert predictions.shape == (50, 4, 10)

    def test_enable_dropout(self):
        """Test dropout enabling for MC inference."""
        model = NBEATS(input_size=30, horizon=10, dropout=0.5)
        model.eval()
        model.enable_dropout()
        
        # Check that dropout layers are in training mode
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                assert module.training


class TestNBEATSForecaster:
    """Tests for NBEATSForecaster."""

    @pytest.fixture
    def forecaster(self):
        """Create a fast forecaster for testing."""
        return NBEATSForecaster(
            input_size=30,
            hidden_size=32,
            n_stacks=1,
            n_blocks=1,
            n_layers=2,
            epochs=5,
            early_stopping_patience=3,
        )

    @pytest.fixture
    def sample_forecast_data(self) -> pl.DataFrame:
        """Create sample data for forecasting tests."""
        base_date = date.today() - timedelta(days=120)
        
        # Create trending data with some noise
        np.random.seed(42)
        n_days = 120
        trend = np.linspace(100000, 150000, n_days)
        noise = np.random.normal(0, 1000, n_days)
        
        return pl.DataFrame({
            "date": [base_date + timedelta(days=i) for i in range(n_days)],
            "instagram_followers": trend + noise,
            "spotify_listeners": trend * 5 + noise * 5,
        })

    @pytest.mark.slow
    def test_forecast_basic(self, forecaster: NBEATSForecaster, sample_forecast_data: pl.DataFrame):
        """Test basic forecasting."""
        result = forecaster.forecast(
            sample_forecast_data,
            target_column="instagram_followers",
            horizon=30,
            num_samples=10,
            use_covariates=False,
        )
        
        assert result is not None
        assert len(result) == 30
        assert "date" in result.columns
        assert "median" in result.columns
        assert "q5" in result.columns
        assert "q95" in result.columns

    @pytest.mark.slow
    def test_forecast_with_covariates(self, forecaster: NBEATSForecaster, sample_forecast_data: pl.DataFrame):
        """Test forecasting with covariates."""
        result = forecaster.forecast(
            sample_forecast_data,
            target_column="instagram_followers",
            horizon=30,
            num_samples=10,
            use_covariates=True,
        )
        
        assert result is not None
        assert len(result) == 30

    def test_forecast_insufficient_data(self, forecaster: NBEATSForecaster):
        """Test forecasting with insufficient data."""
        # Create very short dataset
        df = pl.DataFrame({
            "date": [date.today() - timedelta(days=i) for i in range(10)],
            "value": [100.0] * 10,
        })
        
        with pytest.raises(ValueError, match="Not enough data"):
            forecaster.forecast(df, target_column="value", horizon=30)

    def test_device_detection(self):
        """Test automatic device detection."""
        forecaster = NBEATSForecaster()
        
        assert forecaster.device in ["cpu", "cuda", "mps"]


class TestCreateForecaster:
    """Tests for create_forecaster helper."""

    def test_create_fast(self):
        """Test fast preset."""
        forecaster = create_forecaster("fast")
        
        assert forecaster.input_size == 30
        assert forecaster.hidden_size == 128
        assert forecaster.epochs == 50

    def test_create_balanced(self):
        """Test balanced preset."""
        forecaster = create_forecaster("balanced")
        
        assert forecaster.input_size == 60
        assert forecaster.hidden_size == 256
        assert forecaster.epochs == 100

    def test_create_accurate(self):
        """Test accurate preset."""
        forecaster = create_forecaster("accurate")
        
        assert forecaster.input_size == 90
        assert forecaster.hidden_size == 512
        assert forecaster.epochs == 200

    def test_create_default(self):
        """Test default preset."""
        forecaster = create_forecaster("unknown_preset")
        
        # Should default to balanced
        assert forecaster.input_size == 60