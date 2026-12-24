"""Paths and settings used across the project."""
from pathlib import Path

# Path(__file__) is src/config.py, so parents[1] is the project folder.
# This works on Windows and inside a Linux container.
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "models"
REPORTS_DIR = PROJECT_DIR / "reports"

TRAIN_FILE = DATA_DIR / "train.csv"
TEST_FILE = DATA_DIR / "test.csv"
LABELS_FILE = MODELS_DIR / "labels.json"

# A fixed commit of PolyAI's repository, so everyone gets identical files.
DATA_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/"
)

# SHA-256 fingerprints: a changed or broken download will not match.
FILE_HASHES = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}

NUMBER_OF_CLASSES = 77
VALIDATION_SIZE = 0.1
RANDOM_SEED = 42
