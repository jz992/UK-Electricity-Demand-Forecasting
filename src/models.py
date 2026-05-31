from __future__ import annotations

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.config import RANDOM_STATE


def build_random_forest_model() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=250,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def build_xgboost_model() -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=500,
        learning_rate=0.04,
        max_depth=5,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def _import_tensorflow_layers():
    try:
        from tensorflow.keras.layers import LSTM, Conv1D, Dense, Dropout, Flatten, Input, MaxPooling1D
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.optimizers import Adam
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for LSTM, CNN and CNN-LSTM models. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc

    return Sequential, Dense, LSTM, Conv1D, MaxPooling1D, Flatten, Dropout, Adam, Input


def build_lstm_model(sequence_length: int, n_features: int = 1):
    Sequential, Dense, LSTM, _, _, _, Dropout, Adam, Input = _import_tensorflow_layers()

    model = Sequential(
        [
            Input(shape=(sequence_length, n_features)),
            LSTM(64, return_sequences=False),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
    return model


def build_cnn_model(sequence_length: int, n_features: int = 1):
    Sequential, Dense, _, Conv1D, MaxPooling1D, Flatten, _, Adam, Input = _import_tensorflow_layers()

    model = Sequential(
        [
            Input(shape=(sequence_length, n_features)),
            Conv1D(filters=64, kernel_size=3, activation="relu"),
            MaxPooling1D(pool_size=2),
            Conv1D(filters=32, kernel_size=3, activation="relu"),
            Flatten(),
            Dense(32, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
    return model


def build_cnn_lstm_model(sequence_length: int, n_features: int = 1):
    Sequential, Dense, LSTM, Conv1D, MaxPooling1D, _, Dropout, Adam, Input = _import_tensorflow_layers()

    model = Sequential(
        [
            Input(shape=(sequence_length, n_features)),
            Conv1D(filters=64, kernel_size=3, activation="relu"),
            MaxPooling1D(pool_size=2),
            LSTM(64),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
    return model
