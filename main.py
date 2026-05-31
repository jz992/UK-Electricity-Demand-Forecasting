from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_DATA_PATH,
    FIGURES_DIR,
    HALF_HOURS_PER_DAY,
    HORIZON_24H,
    HORIZON_7D,
    MODELS_DIR,
    RESULTS_DIR,
    TARGET_COLUMN,
)
from src.data_preprocessing import load_data, preprocess_data
from src.evaluation import evaluate_regression, persistence_forecast
from src.feature_engineering import create_deep_learning_sequences, create_ml_features
from src.forecasting import (
    recursive_ml_forecast,
    recursive_sequence_forecast,
    split_forecast_horizons,
)
from src.models import (
    build_cnn_lstm_model,
    build_cnn_model,
    build_lstm_model,
    build_random_forest_model,
    build_xgboost_model,
)
from src.plotting import (
    plot_actual_vs_predicted,
    plot_future_forecast,
    plot_input_target_example,
    plot_model_comparison,
    plot_raw_demand_sample,
)


def prepare_output_directories() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_project_data(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Download NESO Historic Demand Data, "
            "rename it to uk_demand.csv and place it in the data folder."
        )

    raw_data = load_data(str(data_path))
    return preprocess_data(raw_data)


def train_ml_models(df: pd.DataFrame) -> tuple[list[dict], dict]:
    X, y, _ = create_ml_features(df)
    split_index = int(len(X) * 0.8)

    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    results = []
    trained_models = {}

    y_true_base, y_pred_base = persistence_forecast(y_test)
    results.append(evaluate_regression(y_true_base, y_pred_base, "Persistence Baseline"))
    plot_actual_vs_predicted(y_true_base.values, y_pred_base.values, "Persistence Baseline")

    model_builders = {
        "Random Forest": build_random_forest_model,
        "XGBoost": build_xgboost_model,
    }

    for model_name, model_builder in model_builders.items():
        model = model_builder()
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        results.append(evaluate_regression(y_test, predictions, model_name))
        plot_actual_vs_predicted(y_test.values, predictions, model_name)

        trained_models[model_name] = model
        joblib.dump(model, MODELS_DIR / f"{model_name.lower().replace(' ', '_')}.joblib")

    return results, trained_models


def train_deep_learning_models(
    df: pd.DataFrame,
    sequence_length: int,
    epochs: int,
    batch_size: int,
) -> tuple[list[dict], dict]:
    series = df[TARGET_COLUMN].values
    X, y, scaler = create_deep_learning_sequences(series, sequence_length=sequence_length)
    split_index = int(len(X) * 0.8)

    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]

    model_builders = {
        "LSTM": build_lstm_model,
        "CNN": build_cnn_model,
        "CNN-LSTM": build_cnn_lstm_model,
    }

    results = []
    trained_models = {}
    y_test_actual = scaler.inverse_transform(y_test)

    for model_name, model_builder in model_builders.items():
        print(f"\nTraining {model_name}...")
        model = model_builder(sequence_length)
        model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            verbose=0,
        )

        predictions_scaled = model.predict(X_test, verbose=0)
        predictions = scaler.inverse_transform(predictions_scaled)

        results.append(evaluate_regression(y_test_actual, predictions, model_name))
        plot_actual_vs_predicted(
            y_test_actual.flatten(),
            predictions.flatten(),
            model_name,
        )

        model.save(MODELS_DIR / f"{model_name.lower().replace('-', '_')}.keras")
        trained_models[model_name] = {
            "model": model,
            "scaler": scaler,
            "sequence_length": sequence_length,
        }

    return results, trained_models


def choose_best_model(results: list[dict], trained_ml_models: dict) -> str:
    candidate_results = [
        result for result in results if result["Model"] in trained_ml_models
    ]

    if not candidate_results:
        raise ValueError("No trained ML model is available for recursive future forecasting.")

    best_result = min(candidate_results, key=lambda row: row["RMSE"])
    return str(best_result["Model"])


def save_future_forecasts(
    df: pd.DataFrame,
    best_model_name: str,
    best_model,
) -> None:
    forecast_7d = recursive_ml_forecast(
        model=best_model,
        history=df,
        horizon_steps=HORIZON_7D,
        model_name=best_model_name,
    )
    forecast_24h, forecast_7d = split_forecast_horizons(forecast_7d)

    forecast_24h.to_csv(RESULTS_DIR / "forecast_next_24_hours.csv", index=False)
    forecast_7d.to_csv(RESULTS_DIR / "forecast_next_7_days.csv", index=False)

    plot_future_forecast(
        df,
        forecast_24h,
        best_model_name,
        "Next 24 Hours",
        output_name="next_24_hours_forecast",
    )
    plot_future_forecast(
        df,
        forecast_7d,
        best_model_name,
        "Next 7 Days",
        output_name="next_7_days_forecast",
    )


def save_optional_sequence_forecast(
    df: pd.DataFrame,
    dl_models: dict,
    preferred_model: str,
) -> None:
    if preferred_model not in dl_models:
        return

    model_info = dl_models[preferred_model]
    sequence_forecast = recursive_sequence_forecast(
        model=model_info["model"],
        series=df[TARGET_COLUMN].values,
        scaler=model_info["scaler"],
        sequence_length=model_info["sequence_length"],
        horizon_steps=HORIZON_24H,
        start_timestamp=df.index[-1],
        model_name=preferred_model,
    )
    sequence_forecast.to_csv(
        RESULTS_DIR / f"forecast_next_24_hours_{preferred_model.lower().replace('-', '_')}.csv",
        index=False,
    )


def run_pipeline(args: argparse.Namespace) -> None:
    prepare_output_directories()

    data_path = Path(args.data_path)
    df = load_project_data(data_path)

    if len(df) < HALF_HOURS_PER_DAY * 8:
        raise ValueError(
            "At least 8 days of half-hourly observations are required for weekly lag features."
        )

    plot_raw_demand_sample(df, days=args.raw_plot_days)
    plot_input_target_example(df, sequence_length=args.sequence_length)

    print("\nTraining classical machine learning models...")
    ml_results, trained_ml_models = train_ml_models(df)

    dl_results = []
    trained_dl_models = {}
    if not args.skip_deep_learning:
        print("\nTraining deep learning models...")
        dl_results, trained_dl_models = train_deep_learning_models(
            df=df,
            sequence_length=args.sequence_length,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
    else:
        print("\nSkipping deep learning models. Remove --skip-deep-learning to train LSTM, CNN and CNN-LSTM.")

    all_results = ml_results + dl_results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    plot_model_comparison(results_df)

    best_model_name = choose_best_model(all_results, trained_ml_models)
    print(f"\nBest model for recursive future forecasting: {best_model_name}")
    save_future_forecasts(df, best_model_name, trained_ml_models[best_model_name])
    save_optional_sequence_forecast(df, trained_dl_models, preferred_model="CNN-LSTM")

    print("\nSaved outputs:")
    print(f"- {RESULTS_DIR / 'model_comparison.csv'}")
    print(f"- {RESULTS_DIR / 'forecast_next_24_hours.csv'}")
    print(f"- {RESULTS_DIR / 'forecast_next_7_days.csv'}")
    print(f"- {FIGURES_DIR}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="UK electricity demand forecasting with ML, LSTM, CNN and CNN-LSTM models."
    )
    parser.add_argument(
        "--data-path",
        default=str(DEFAULT_DATA_PATH),
        help="Path to NESO Historic Demand Data CSV.",
    )
    parser.add_argument(
        "--skip-deep-learning",
        action="store_true",
        help="Train only Persistence, Random Forest and XGBoost.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Epochs for LSTM, CNN and CNN-LSTM models.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for deep learning models.",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=HALF_HOURS_PER_DAY,
        help="Number of half-hourly observations used by sequence models.",
    )
    parser.add_argument(
        "--raw-plot-days",
        type=int,
        default=7,
        help="Number of recent days to show in the raw demand plot.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    np.random.seed(42)
    run_pipeline(parse_args())
