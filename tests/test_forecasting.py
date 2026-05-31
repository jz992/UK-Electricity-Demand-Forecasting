import pandas as pd

from src.config import HORIZON_24H, HORIZON_7D
from src.forecasting import split_forecast_horizons


def test_split_forecast_horizons_returns_expected_lengths():
    forecast = pd.DataFrame(
        {
            "datetime": pd.date_range("2024-01-01", periods=HORIZON_7D, freq="30min"),
            "forecast_demand_mw": range(HORIZON_7D),
            "model": "Test Model",
        }
    )

    forecast_24h, forecast_7d = split_forecast_horizons(forecast)

    assert len(forecast_24h) == HORIZON_24H
    assert len(forecast_7d) == HORIZON_7D
