import pandas as pd

from src.feature_engineering import ML_FEATURES, create_ml_features


def test_create_ml_features_has_no_missing_values_after_warmup():
    periods = 400
    index = pd.date_range("2024-01-01", periods=periods, freq="30min")
    data = pd.DataFrame(
        {
            "nd": [30000 + (i % 48) * 100 for i in range(periods)],
        },
        index=index,
    )

    X, y, engineered = create_ml_features(data)

    assert list(X.columns) == ML_FEATURES
    assert len(X) == len(y) == len(engineered)
    assert not X.isna().any().any()
    assert not y.isna().any()
