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
        from tensorflow.keras.layers import LSTM, Conv1D, Dense, Dropout, Flatten, MaxPooling1D
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.optimizers import Adam
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for LSTM, CNN and CNN-LSTM models. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc

    return Sequential, Dense, LSTM, Conv1D, MaxPooling1D, Flatten, Dropout, Adam


def build_lstm_model(sequence_length: int):
    Sequential, Dense, LSTM, _, _, _, Dropout, Adam = _import_tensorflow_layers()

    model = Sequential(
        [
            LSTM(64, input_shape=(sequence_length, 1), return_sequences=False),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
    return model


def build_cnn_model(sequence_length: int):
    Sequential, Dense, _, Conv1D, MaxPooling1D, Flatten, _, Adam = _import_tensorflow_layers()

    model = Sequential(
        [
            Conv1D(filters=64, kernel_size=3, activation="relu", input_shape=(sequence_length, 1)),
            MaxPooling1D(pool_size=2),
            Conv1D(filters=32, kernel_size=3, activation="relu"),
            Flatten(),
            Dense(32, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
    return model


def build_cnn_lstm_model(sequence_length: int):
    Sequential, Dense, LSTM, Conv1D, MaxPooling1D, _, Dropout, Adam = _import_tensorflow_layers()

    model = Sequential(
        [
            Conv1D(filters=64, kernel_size=3, activation="relu", input_shape=(sequence_length, 1)),
            MaxPooling1D(pool_size=2),
            LSTM(64),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
    return model
