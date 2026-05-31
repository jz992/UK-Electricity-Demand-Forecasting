from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_regression(y_true, y_pred, model_name: str) -> dict[str, float | str]:
    y_true_array = np.asarray(y_true).reshape(-1)
    y_pred_array = np.asarray(y_pred).reshape(-1)

    mae = mean_absolute_error(y_true_array, y_pred_array)
    rmse = np.sqrt(mean_squared_error(y_true_array, y_pred_array))
    r2 = r2_score(y_true_array, y_pred_array)

    print(f"\n{model_name}")
    print(f"MAE  : {mae:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R2   : {r2:.4f}")

    return {
        "Model": model_name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }


def persistence_forecast(y_test: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Baseline forecast: current demand equals the previous half-hour demand."""
    y_pred = y_test.shift(1).dropna()
    y_true = y_test.loc[y_pred.index]

    return y_true, y_pred
