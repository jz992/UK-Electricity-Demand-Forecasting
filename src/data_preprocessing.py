from __future__ import annotations

import pandas as pd

from src.config import DATETIME_COLUMN, TARGET_COLUMN


def load_data(file_path: str) -> pd.DataFrame:
    """Load a NESO historic demand CSV and normalize column names."""
    df = pd.read_csv(file_path)
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )
    return df


def _parse_settlement_date(series: pd.Series) -> pd.Series:
    date_formats = ["%d-%b-%y", "%d-%b-%Y", "%d/%m/%Y", "%Y-%m-%d"]

    best_parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    best_success_rate = 0.0

    for date_format in date_formats:
        parsed = pd.to_datetime(series, format=date_format, errors="coerce")
        success_rate = 1 - parsed.isna().mean()

        if success_rate > best_success_rate:
            best_parsed = parsed
            best_success_rate = success_rate

    if best_success_rate > 0.5:
        return best_parsed

    return pd.to_datetime(series, errors="coerce", dayfirst=True)


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean NESO demand data and create a half-hourly datetime index."""
    required_columns = {"settlement_date", TARGET_COLUMN}
    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            "Missing required column(s): "
            + ", ".join(sorted(missing_columns))
            + ". Expected NESO columns include settlement_date, settlement_period and nd."
        )

    data = df.copy()
    data["settlement_date"] = _parse_settlement_date(data["settlement_date"])
    data[TARGET_COLUMN] = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")

    if "settlement_period" in data.columns:
        data["settlement_period"] = pd.to_numeric(
            data["settlement_period"],
            errors="coerce",
        )
        data[DATETIME_COLUMN] = data["settlement_date"] + pd.to_timedelta(
            (data["settlement_period"] - 1) * 30,
            unit="min",
        )
    else:
        data[DATETIME_COLUMN] = data["settlement_date"]

    data = data.dropna(subset=[DATETIME_COLUMN, TARGET_COLUMN])
    data = data.sort_values(DATETIME_COLUMN)
    data = data.drop_duplicates(subset=[DATETIME_COLUMN], keep="last")
    data = data.set_index(DATETIME_COLUMN)

    return data
