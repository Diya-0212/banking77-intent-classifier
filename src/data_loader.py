"""Download, check and load Banking77. Run with: python -m src.data_loader"""
import hashlib
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.preprocessing import (
    build_label_list,
    clean_text,
    encode_labels,
    save_label_list,
)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_data():
    """Download the official CSV files and verify their fingerprints."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    for file_name, expected_hash in config.FILE_HASHES.items():
        path = config.DATA_DIR / file_name
        if not path.exists():
            print("Downloading", file_name)
            urllib.request.urlretrieve(config.DATA_URL + file_name, path)

        if file_hash(path) != expected_hash:
            raise ValueError(f"{path} is corrupted or changed. Delete it and retry.")
        print(file_name, "verified")


def load_data():
    """Return (train_table, test_table, label_list)."""
    train = pd.read_csv(config.TRAIN_FILE).rename(columns={"category": "label"})
    test = pd.read_csv(config.TEST_FILE).rename(columns={"category": "label"})

    # The label list comes from training data only.
    label_list = build_label_list(train["label"])

    for table in (train, test):
        table["clean_text"] = table["text"].apply(clean_text)
        table["label_id"] = encode_labels(table["label"], label_list)

    return train, test, label_list


def split_train_validation(train):
    """Split the TRAINING data for choosing settings. The test set is not used."""
    return train_test_split(
        train,
        test_size=config.VALIDATION_SIZE,
        stratify=train["label_id"],  # same class proportions in both parts
        random_state=config.RANDOM_SEED,  # same split every run
    )


def main():
    download_data()
    train, test, label_list = load_data()
    train_part, validation_part = split_train_validation(train)
    save_label_list(label_list, config.LABELS_FILE)

    print("Official train rows:", len(train))
    print("Official test rows:", len(test))
    print("Intents:", len(label_list))
    print("Training part:", len(train_part))
    print("Validation part:", len(validation_part))
    print("Saved labels to", config.LABELS_FILE)


if __name__ == "__main__":
    main()
