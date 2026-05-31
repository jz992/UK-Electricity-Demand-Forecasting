from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_DATA_PATH, FIGURES_DIR, RESULTS_DIR, TARGET_COLUMN
from src.data_preprocessing import load_data, preprocess_data
from src.feature_engineering import add_lag_features, add_time_features
from src.plotting import plot_actual_vs_predicted


def import_keras():
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.layers import (
        LSTM,
        Conv1D,
        Dense,
        Dropout,
        Flatten,
        Input,
        MaxPooling1D,
    )
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam

    return {
        "EarlyStopping": EarlyStopping,
        "ReduceLROnPlateau": ReduceLROnPlateau,
        "LSTM": LSTM,
        "Conv1D": Conv1D,
        "Dense": Dense,
        "Dropout": Dropout,
        "Flatten": Flatten,
        "Input": Input,
        "MaxPooling1D": MaxPooling1D,
        "Sequential": Sequential,
        "Adam": Adam,
    }


def make_feature_frame(df: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, list[str]]:
    if mode == "univariate":
        return df[[TARGET_COLUMN]].copy(), [TARGET_COLUMN]

    data = add_time_features(df)

    if mode == "calendar":
        columns = [
            TARGET_COLUMN,
            "hour_sin",
            "hour_cos",
            "day_of_week_sin",
            "day_of_week_cos",
            "month_sin",
            "month_cos",
            "is_weekend",
        ]
        return data[columns].dropna(), columns

    if mode == "engineered":
        data = add_lag_features(data)
        columns = [
            TARGET_COLUMN,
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
        return data[columns].dropna(), columns

    raise ValueError(f"Unknown feature mode: {mode}")


def make_sequences(
    features: pd.DataFrame,
    feature_columns: list[str],
    sequence_length: int,
    train_fraction: float = 0.8,
):
    split_index = int(len(features) * train_fraction)

    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()
    feature_scaler.fit(features.iloc[:split_index][feature_columns])
    target_scaler.fit(features.iloc[:split_index][[TARGET_COLUMN]])

    scaled_features = feature_scaler.transform(features[feature_columns])
    scaled_target = target_scaler.transform(features[[TARGET_COLUMN]])

    X_train, X_test, y_train, y_test = [], [], [], []
    for target_index in range(sequence_length, len(features)):
        X_sample = scaled_features[target_index - sequence_length : target_index]
        y_sample = scaled_target[target_index]

        if target_index < split_index:
            X_train.append(X_sample)
            y_train.append(y_sample)
        else:
            X_test.append(X_sample)
            y_test.append(y_sample)

    return (
        np.array(X_train),
        np.array(X_test),
        np.array(y_train),
        np.array(y_test),
        target_scaler,
    )


def build_model(config: dict, n_features: int):
    k = import_keras()
    model_type = config["model_type"]
    sequence_length = config["sequence_length"]
    learning_rate = config.get("learning_rate", 0.001)
    dropout = config.get("dropout", 0.1)
    dense_units = config.get("dense_units", 64)

    layers = [k["Input"](shape=(sequence_length, n_features))]

    if model_type == "LSTM":
        units = config.get("units", 96)
        if config.get("stacked", False):
            layers.extend(
                [
                    k["LSTM"](units, return_sequences=True),
                    k["Dropout"](dropout),
                    k["LSTM"](max(units // 2, 32), return_sequences=False),
                ]
            )
        else:
            layers.append(k["LSTM"](units, return_sequences=False))
        layers.extend([k["Dropout"](dropout), k["Dense"](dense_units, activation="relu")])

    elif model_type == "CNN":
        filters = config.get("filters", 96)
        kernel_size = config.get("kernel_size", 5)
        layers.extend(
            [
                k["Conv1D"](filters=filters, kernel_size=kernel_size, activation="relu", padding="causal"),
                k["MaxPooling1D"](pool_size=2),
                k["Dropout"](dropout),
                k["Conv1D"](filters=max(filters // 2, 32), kernel_size=kernel_size, activation="relu", padding="causal"),
                k["MaxPooling1D"](pool_size=2),
                k["Flatten"](),
                k["Dense"](dense_units, activation="relu"),
                k["Dropout"](dropout),
            ]
        )

    elif model_type == "CNN-LSTM":
        filters = config.get("filters", 96)
        kernel_size = config.get("kernel_size", 5)
        lstm_units = config.get("lstm_units", 96)
        layers.extend(
            [
                k["Conv1D"](filters=filters, kernel_size=kernel_size, activation="relu", padding="causal"),
                k["MaxPooling1D"](pool_size=2),
                k["Dropout"](dropout),
                k["LSTM"](lstm_units),
                k["Dropout"](dropout),
                k["Dense"](dense_units, activation="relu"),
            ]
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    layers.append(k["Dense"](1))
    model = k["Sequential"](layers)
    model.compile(optimizer=k["Adam"](learning_rate=learning_rate), loss="mse")
    return model


def evaluate(actual, predicted, config: dict) -> dict:
    actual = np.asarray(actual).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    result = {
        **config,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }
    print(
        f"{config['name']}: MAE={mae:.2f}, RMSE={rmse:.2f}, R2={r2:.4f}"
    )
    return result


def train_and_evaluate(df: pd.DataFrame, config: dict):
    np.random.seed(config.get("seed", 42))
    features, feature_columns = make_feature_frame(df, config["feature_mode"])
    X_train, X_test, y_train, y_test, scaler = make_sequences(
        features,
        feature_columns,
        sequence_length=config["sequence_length"],
    )

    k = import_keras()
    callbacks = [
        k["EarlyStopping"](
            monitor="val_loss",
            patience=config.get("patience", 4),
            restore_best_weights=True,
        ),
        k["ReduceLROnPlateau"](
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
        ),
    ]

    model = build_model(config, n_features=X_train.shape[2])
    history = model.fit(
        X_train,
        y_train,
        epochs=config.get("epochs", 30),
        batch_size=config.get("batch_size", 64),
        validation_split=0.1,
        callbacks=callbacks,
        verbose=0,
    )

    pred_scaled = model.predict(X_test, verbose=0)
    predicted = scaler.inverse_transform(pred_scaled)
    actual = scaler.inverse_transform(y_test)
    result = evaluate(actual, predicted, config)
    result["epochs_trained"] = len(history.history["loss"])

    return result, actual.flatten(), predicted.flatten()


def main() -> None:
    df = preprocess_data(load_data(str(DEFAULT_DATA_PATH)))

    configs = [
        {
            "name": "LSTM_stacked_engineered_seq96_u128",
            "model_type": "LSTM",
            "feature_mode": "engineered",
            "sequence_length": 96,
            "units": 128,
            "dense_units": 64,
            "dropout": 0.1,
            "learning_rate": 0.001,
            "stacked": True,
            "epochs": 30,
            "batch_size": 64,
        },
        {
            "name": "LSTM_calendar_seq48_u128",
            "model_type": "LSTM",
            "feature_mode": "calendar",
            "sequence_length": 48,
            "units": 128,
            "dense_units": 64,
            "dropout": 0.1,
            "learning_rate": 0.001,
            "epochs": 30,
            "batch_size": 64,
        },
        {
            "name": "CNN_univariate_seq48_f128_k5",
            "model_type": "CNN",
            "feature_mode": "univariate",
            "sequence_length": 48,
            "filters": 128,
            "kernel_size": 5,
            "dense_units": 64,
            "dropout": 0.1,
            "learning_rate": 0.001,
            "epochs": 30,
            "batch_size": 64,
        },
        {
            "name": "CNN_univariate_seq96_f128_k5",
            "model_type": "CNN",
            "feature_mode": "univariate",
            "sequence_length": 96,
            "filters": 128,
            "kernel_size": 5,
            "dense_units": 64,
            "dropout": 0.1,
            "learning_rate": 0.001,
            "epochs": 30,
            "batch_size": 64,
        },
        {
            "name": "CNN_calendar_seq48_f128_k5",
            "model_type": "CNN",
            "feature_mode": "calendar",
            "sequence_length": 48,
            "filters": 128,
            "kernel_size": 5,
            "dense_units": 64,
            "dropout": 0.1,
            "learning_rate": 0.001,
            "epochs": 30,
            "batch_size": 64,
        },
        {
            "name": "CNNLSTM_calendar_seq48_f128_l128",
            "model_type": "CNN-LSTM",
            "feature_mode": "calendar",
            "sequence_length": 48,
            "filters": 128,
            "kernel_size": 5,
            "lstm_units": 128,
            "dense_units": 64,
            "dropout": 0.1,
            "learning_rate": 0.001,
            "epochs": 30,
            "batch_size": 64,
        },
        {
            "name": "CNNLSTM_univariate_seq48_f128_l128",
            "model_type": "CNN-LSTM",
            "feature_mode": "univariate",
            "sequence_length": 48,
            "filters": 128,
            "kernel_size": 5,
            "lstm_units": 128,
            "dense_units": 64,
            "dropout": 0.1,
            "learning_rate": 0.001,
            "epochs": 30,
            "batch_size": 64,
        },
    ]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []
    best_by_model = {}

    for config in configs:
        print(f"\nRunning {config['name']}")
        result, actual, predicted = train_and_evaluate(df, config)
        all_results.append(result)

        model_type = config["model_type"]
        if model_type not in best_by_model or result["RMSE"] < best_by_model[model_type]["result"]["RMSE"]:
            best_by_model[model_type] = {
                "result": result,
                "actual": actual,
                "predicted": predicted,
            }

    results_df = pd.DataFrame(all_results).sort_values("RMSE")
    results_df.to_csv(RESULTS_DIR / "architecture_tuning_results.csv", index=False)

    best_rows = []
    for model_type, payload in best_by_model.items():
        best_rows.append(payload["result"])
        plot_actual_vs_predicted(payload["actual"], payload["predicted"], model_type)

    best_df = pd.DataFrame(best_rows).sort_values("RMSE")
    best_df.to_csv(RESULTS_DIR / "best_architecture_tuned_results.csv", index=False)
    (RESULTS_DIR / "best_architecture_tuned_config.json").write_text(
        json.dumps(best_rows, indent=2),
        encoding="utf-8",
    )

    print("\nBest architecture-tuned results:")
    print(best_df[["model_type", "name", "MAE", "RMSE", "R2", "epochs_trained"]])


if __name__ == "__main__":
    main()
