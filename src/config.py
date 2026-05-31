from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

TARGET_COLUMN = "nd"
DATETIME_COLUMN = "datetime"
DEFAULT_DATA_PATH = DATA_DIR / "uk_demand.csv"
SAMPLE_DATA_PATH = DATA_DIR / "sample_uk_demand.csv"

HALF_HOURS_PER_DAY = 48
HORIZON_24H = HALF_HOURS_PER_DAY
HORIZON_7D = HALF_HOURS_PER_DAY * 7

RANDOM_STATE = 42
