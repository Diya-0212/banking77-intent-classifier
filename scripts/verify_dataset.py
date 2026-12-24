from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

EXPECTED_TRAIN_ROWS = 10003
EXPECTED_TEST_ROWS = 3080
EXPECTED_INTENTS = 77

def verify_dataset():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    assert len(train) == EXPECTED_TRAIN_ROWS
    assert len(test) == EXPECTED_TEST_ROWS

    assert set(train.columns) == {"text", "category"}
    assert set(test.columns) == {"text", "category"}

    assert not train.isnull().any().any()
    assert not test.isnull().any().any()

    assert train["category"].nunique() == EXPECTED_INTENTS
    assert set(train["category"]) == set(test["category"])

    print("Training rows:", len(train))
    print("Testing rows:", len(test))
    print("Unique intents:", train["category"].nunique())
    print("All dataset verification checks passed!")

if __name__ == "__main__":
    verify_dataset()