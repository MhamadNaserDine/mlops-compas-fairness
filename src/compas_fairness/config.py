"""Central configuration: every fixed choice of the project lives here."""
from pathlib import Path

# Reproducibility
SEED = 42
TEST_SIZE = 0.30

# Paths: src/compas_fairness/config.py -> parents[2] is the repo root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
MODEL_CARD_DIR = PROJECT_ROOT / "model_card"
MODELS_DIR = PROJECT_ROOT / "models"

# Data source: ProPublica, "Machine Bias" (2016)
RAW_CSV_URL = (
    "https://raw.githubusercontent.com/propublica/compas-analysis/"
    "master/compas-scores-two-years.csv"
)
RAW_CSV = DATA_RAW / "compas-scores-two-years.csv"
TRAIN_CSV = DATA_PROCESSED / "train.csv"
TEST_CSV = DATA_PROCESSED / "test.csv"

# Problem definition
TARGET = "two_year_recid"                    # Y
SENSITIVE = "race"                           # A
GROUPS = ["African-American", "Caucasian"]   # the two groups compared

# Vendor score: high risk = decile_score >= 5
VENDOR_SCORE = "decile_score"
VENDOR_THRESHOLD = 5

# Own model features (race is NOT a feature)
NUM_FEATURES = ["age", "priors_count"]
CAT_FEATURES = ["c_charge_degree"]           # "F" (felony) / "M" (misdemeanor)

# Fairness quality gate (lecture): equalized-odds difference must be <= 0.10
EOD_GATE = 0.10
