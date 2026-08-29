from os import environ
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INSTANCE_DIR = BASE_DIR / "instance"
DATABASE_PATH = Path(environ.get("NOISEML_DATABASE") or INSTANCE_DIR / "noise.db")

DATA_DIR = BASE_DIR / "data"
DATASET_CSV = DATA_DIR / "noise_data.csv"

ARTIFACTS_DIR = BASE_DIR / "ml" / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "noise_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

CHARTS_DIR = BASE_DIR / "static" / "charts"

SECRET_KEY = "sathyaa-rakshan-arun-vivian-jai"
SQLALCHEMY_DATABASE_URI = f"sqlite:///{DATABASE_PATH}"
RECORDS_PER_PAGE = 25

STUDY_NOISE_THRESHOLD_DB = 55.0

MIN_NOISE_DB = 20.0
MAX_NOISE_DB = 130.0

MIN_HOUR = 0
MAX_HOUR = 23

# Microphone calibration offset (dB)
# This converts raw dBFS from microphone to estimated environmental dB
# Value is approximate and should be adjusted based on testing
MIC_CALIBRATION_OFFSET_DB = 81.7

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

LOCATION_CATEGORIES = [
    "Library",
    "Classroom",
    "Computer Lab",
    "Cafeteria",
    "Hostel",
    "Roadside",
    "Sports Ground",
    "Other",
]

NOISE_SOURCES = ["synthetic", "manual", "sensor"]