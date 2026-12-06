
from pathlib import Path

# Project information
PROJECT_NAME = "ProcrastinationSense"
PROJECT_VERSION = "1.0.0"

# Root directory
BASE_DIR = Path(__file__).resolve().parent

# Dataset directories
DATASET_DIR = BASE_DIR / "dataset"
RAW_DATA_DIR = DATASET_DIR / "raw"
PROCESSED_DATA_DIR = DATASET_DIR / "processed"

# Project directories
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
SOURCE_DIR = BASE_DIR / "src"
MODELS_DIR = BASE_DIR / "models"
DASHBOARD_DIR = BASE_DIR / "dashboard"

# Output directories
OUTPUT_DIR = BASE_DIR / "outputs"
GRAPHS_DIR = OUTPUT_DIR / "graphs"
REPORTS_DIR = OUTPUT_DIR / "reports"
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"

# Dataset
DATASET_NAME = "OULAD"

# Training configuration
RANDOM_STATE = 42
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.15

# Sequence configuration
SEQUENCE_LENGTH = 30

# Neural network configuration
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001

# Hardware
DEVICE = "cpu"

# Classification labels
BEHAVIOR_CLASSES = [
    "Low",
    "Moderate",
    "High"
]

# Automatically create directories
DIRECTORIES = [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    NOTEBOOKS_DIR,
    SOURCE_DIR,
    MODELS_DIR,
    GRAPHS_DIR,
    REPORTS_DIR,
    PREDICTIONS_DIR,
    DASHBOARD_DIR
]

for directory in DIRECTORIES:
    directory.mkdir(parents=True, exist_ok=True)

print(f"{PROJECT_NAME} configuration loaded successfully!")
