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
from src.models import build_cnn_lstm_model, build_cnn_model, build_lstm_model
from src.plotting import plot_actual_vs_predicted, plot_model_comparison


def make_feature_frame(df: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, list[str]]:
    data = add_time_features(df)

    if mode == "calendar":
        feature_columns = [
            TARGET_COLUMN,
            "hour_sin",
            "hour_cos",
            "day_of_week_sin",
            "day_of_week_cos",
            "month_sin",
            "month_cos",
            "is_weekend",
        ]
        return data[feature_columns].dropna(), feature_columns

    if mode == "engineered":
        data = add_lag_features(data)
        feature_columns = [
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
        return data[feature_columns].dropna(), feature_columns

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


def evaluate(y_true, y_pred, model_name: str) -> dict:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"{model_name}: MAE={mae:.2f}, RMSE={rmse:.2f}, R2={r2:.4f}")
    return {
        "Model": model_name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }


def train_one(builder, name: str, X_train, X_test, y_train, y_test, scaler, epochs: int, batch_size: int):
    model = builder(X_train.shape[1], n_features=X_train.shape[2])
    model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=0,
    )
    pred_scaled = model.predict(X_test, verbose=0)
    pred = scaler.inverse_transform(pred_scaled)
    actual = scaler.inverse_transform(y_test)
    return evaluate(actual, pred, name), actual.flatten(), pred.flatten()


def main() -> None:
    np.random.seed(42)

    data = preprocess_data(load_data(str(DEFAULT_DATA_PATH)))
    configs = [
        {"mode": "calendar", "sequence_length": 48, "epochs": 20, "batch_size": 64},
        {"mode": "calendar", "sequence_length": 96, "epochs": 20, "batch_size": 64},
        {"mode": "engineered", "sequence_length": 48, "epochs": 20, "batch_size": 64},
        {"mode": "engineered", "sequence_length": 96, "epochs": 20, "batch_size": 64},
    ]

    all_results = []
    best_outputs = {}

    for config in configs:
        features, feature_columns = make_feature_frame(data, config["mode"])
        X_train, X_test, y_train, y_test, scaler = make_sequences(
            features,
            feature_columns,
            sequence_length=config["sequence_length"],
        )

        label = f"{config['mode']}_seq{config['sequence_length']}"
        print(f"\nRunning {label} with {len(feature_columns)} features")

        builders = {
            "LSTM": build_lstm_model,
            "CNN": build_cnn_model,
            "CNN-LSTM": build_cnn_lstm_model,
        }

        for model_name, builder in builders.items():
            result, actual, pred = train_one(
                builder,
                f"{model_name} {label}",
                X_train,
                X_test,
                y_train,
                y_test,
                scaler,
                epochs=config["epochs"],
                batch_size=config["batch_size"],
            )
            result.update(config)
            all_results.append(result)

            key = model_name
            if key not in best_outputs or result["RMSE"] < best_outputs[key]["result"]["RMSE"]:
                best_outputs[key] = {"result": result, "actual": actual, "pred": pred}

    results_df = pd.DataFrame(all_results).sort_values("RMSE")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_DIR / "multivariate_tuning_results.csv", index=False)

    comparison_rows = []
    for model_name, payload in best_outputs.items():
        comparison_rows.append(
            {
                "Model": model_name,
                "MAE": payload["result"]["MAE"],
                "RMSE": payload["result"]["RMSE"],
                "R2": payload["result"]["R2"],
            }
        )
        plot_actual_vs_predicted(payload["actual"], payload["pred"], model_name)

    comparison_df = pd.DataFrame(comparison_rows).sort_values("RMSE")
    comparison_df.to_csv(RESULTS_DIR / "best_multivariate_dl_results.csv", index=False)
    plot_model_comparison(comparison_df)

    summary = {
        model_name: payload["result"] for model_name, payload in best_outputs.items()
    }
    Path(RESULTS_DIR / "best_multivariate_dl_config.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nBest multivariate deep learning results:")
    print(comparison_df)


if __name__ == "__main__":
    main()
