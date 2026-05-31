from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.config import FIGURES_DIR


def _safe_filename(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def plot_actual_vs_predicted(y_true, y_pred, model_name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 5))
    plt.plot(y_true[:300], label="Actual Demand", linewidth=2)
    plt.plot(y_pred[:300], label="Predicted Demand", linewidth=2)
    plt.xlabel("Time Step")
    plt.ylabel("Electricity Demand (MW)")
    plt.title(f"Actual vs Predicted Demand - {model_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{_safe_filename(model_name)}_actual_vs_predicted.png", dpi=300)
    plt.close()


def plot_future_forecast(
    historical_data: pd.DataFrame,
    forecast_data: pd.DataFrame,
    model_name: str,
    horizon_label: str,
    output_name: str | None = None,
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    recent_history = historical_data.tail(336)

    plt.figure(figsize=(13, 5))
    plt.plot(
        recent_history.index,
        recent_history["nd"],
        label="Recent Historical Demand",
        linewidth=2,
    )
    plt.plot(
        forecast_data["datetime"],
        forecast_data["forecast_demand_mw"],
        label=f"{horizon_label} Forecast",
        linewidth=2,
    )
    plt.xlabel("Datetime")
    plt.ylabel("Electricity Demand (MW)")
    plt.title(f"{horizon_label} Electricity Demand Forecast - {model_name}")
    plt.legend()
    plt.tight_layout()
    filename = output_name or f"{_safe_filename(model_name)}_{_safe_filename(horizon_label)}_forecast"
    plt.savefig(FIGURES_DIR / f"{filename}.png", dpi=300)
    plt.close()


def plot_model_comparison(results_df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    ordered = results_df.sort_values("RMSE", ascending=True)

    plt.figure(figsize=(10, 5))
    bars = plt.bar(ordered["Model"], ordered["RMSE"])
    plt.xlabel("Model")
    plt.ylabel("RMSE (MW)")
    plt.title("Model Comparison by RMSE")
    plt.xticks(rotation=30, ha="right")

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{height:.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison.png", dpi=300)
    plt.close()
