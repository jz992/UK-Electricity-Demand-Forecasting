from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.config import HALF_HOURS_PER_DAY, TARGET_COLUMN


ML_FEATURES = [
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "lag_1",
    "lag_2",
    "lag_48",
    "lag_336",
    "rolling_48_mean",
    "rolling_48_std",
    "rolling_336_mean",
    "rolling_336_std",
]


def add_time_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical calendar features for half-hourly electricity demand."""
    df = data.copy()

    hour_fraction = df.index.hour + df.index.minute / 60
    df["hour_sin"] = np.sin(2 * np.pi * hour_fraction / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour_fraction / 24)

    day_of_week = df.index.dayofweek
    df["day_of_week_sin"] = np.sin(2 * np.pi * day_of_week / 7)
    df["day_of_week_cos"] = np.cos(2 * np.pi * day_of_week / 7)

    month = df.index.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    df["is_weekend"] = day_of_week.isin([5, 6]).astype(int)

    return df


def add_lag_features(data: pd.DataFrame, target_col: str = TARGET_COLUMN) -> pd.DataFrame:
    """Add lag and rolling features using only values available before prediction time."""
    df = data.copy()
    shifted_target = df[target_col].shift(1)

    df["lag_1"] = df[target_col].shift(1)
    df["lag_2"] = df[target_col].shift(2)
    df["lag_48"] = df[target_col].shift(HALF_HOURS_PER_DAY)
    df["lag_336"] = df[target_col].shift(HALF_HOURS_PER_DAY * 7)

    df["rolling_48_mean"] = shifted_target.rolling(HALF_HOURS_PER_DAY).mean()
    df["rolling_48_std"] = shifted_target.rolling(HALF_HOURS_PER_DAY).std()
    df["rolling_336_mean"] = shifted_target.rolling(HALF_HOURS_PER_DAY * 7).mean()
    df["rolling_336_std"] = shifted_target.rolling(HALF_HOURS_PER_DAY * 7).std()

    return df


def create_ml_features(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Create tabular ML features for Random Forest and XGBoost."""
    engineered = add_lag_features(add_time_features(data))
    engineered = engineered.dropna(subset=ML_FEATURES + [TARGET_COLUMN])

    X = engineered[ML_FEATURES]
    y = engineered[TARGET_COLUMN]

    return X, y, engineered


def create_deep_learning_sequences(
    series: np.ndarray,
    sequence_length: int = HALF_HOURS_PER_DAY,
) -> tuple[np.ndarray, np.ndarray, MinMaxScaler]:
    """Create supervised sequences: previous 24 hours -> next half-hour demand."""
    scaler = MinMaxScaler()
    scaled_series = scaler.fit_transform(series.reshape(-1, 1))

    X, y = [], []
    for i in range(sequence_length, len(scaled_series)):
        X.append(scaled_series[i - sequence_length : i])
        y.append(scaled_series[i])

    return np.array(X), np.array(y), scaler
