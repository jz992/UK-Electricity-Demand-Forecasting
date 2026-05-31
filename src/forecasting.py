from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import HALF_HOURS_PER_DAY, TARGET_COLUMN
from src.feature_engineering import ML_FEATURES, add_lag_features, add_time_features


def _next_timestamp(index: pd.DatetimeIndex) -> pd.Timestamp:
    inferred_freq = pd.infer_freq(index)

    if inferred_freq:
        return index[-1] + pd.tseries.frequencies.to_offset(inferred_freq)

    return index[-1] + pd.Timedelta(minutes=30)


def recursive_ml_forecast(
    model,
    history: pd.DataFrame,
    horizon_steps: int,
    model_name: str,
    target_col: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Forecast unseen future demand recursively using a trained tabular model."""
    future_history = history[[target_col]].copy().sort_index()
    forecasts = []

    for _ in range(horizon_steps):
        timestamp = _next_timestamp(future_history.index)
        placeholder = pd.DataFrame({target_col: [np.nan]}, index=[timestamp])
        candidate_history = pd.concat([future_history, placeholder])

        features_df = add_lag_features(add_time_features(candidate_history), target_col=target_col)
        feature_row = features_df.loc[[timestamp], ML_FEATURES]

        if feature_row.isna().any(axis=None):
            raise ValueError(
                "Not enough history to create all forecasting features. "
                "At least 7 days of half-hourly demand data is required."
            )

        prediction = float(model.predict(feature_row)[0])
        future_history.loc[timestamp, target_col] = prediction
        forecasts.append(
            {
                "datetime": timestamp,
                "forecast_demand_mw": prediction,
                "model": model_name,
            }
        )

    return pd.DataFrame(forecasts)


def recursive_sequence_forecast(
    model,
    series: np.ndarray,
    scaler,
    sequence_length: int,
    horizon_steps: int,
    start_timestamp: pd.Timestamp,
    model_name: str,
) -> pd.DataFrame:
    """Forecast future demand recursively using LSTM, CNN or CNN-LSTM sequence models."""
    scaled_history = scaler.transform(series.reshape(-1, 1)).reshape(-1).tolist()
    forecasts = []
    timestamp = start_timestamp

    for _ in range(horizon_steps):
        input_sequence = np.array(scaled_history[-sequence_length:]).reshape(1, sequence_length, 1)
        scaled_prediction = float(model.predict(input_sequence, verbose=0)[0][0])
        demand_prediction = float(
            scaler.inverse_transform(np.array([[scaled_prediction]]))[0][0]
        )

        timestamp = timestamp + pd.Timedelta(minutes=30)
        scaled_history.append(scaled_prediction)
        forecasts.append(
            {
                "datetime": timestamp,
                "forecast_demand_mw": demand_prediction,
                "model": model_name,
            }
        )

    return pd.DataFrame(forecasts)


def split_forecast_horizons(forecast_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return next 24 hours and next 7 days from a half-hourly forecast."""
    forecast_24h = forecast_df.head(HALF_HOURS_PER_DAY).copy()
    forecast_7d = forecast_df.head(HALF_HOURS_PER_DAY * 7).copy()
    return forecast_24h, forecast_7d
