"""Train the LSTM classifier. Run with: python -m src.train_lstm"""
import json
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score
from tensorflow import keras

from src import config
from src.data_loader import load_data, split_train_validation
from src.evaluate import evaluate_model  # also selects the file-only chart backend
from src.predict import (
    LSTM_MODEL_FILE,
    LSTM_SETTINGS_FILE,
    load_lstm,
    lstm_probabilities,
    make_vectorizer,
)
from src.preprocessing import save_label_list

SEQUENCE_LENGTH = 45  # 99% of training queries have at most 43 words
EMBEDDING_SIZE = 128
LSTM_UNITS = 128
DROPOUT = 0.3
BATCH_SIZE = 32
MAX_EPOCHS = 40
PATIENCE = 4


def build_model(vocabulary_size):
    model = keras.Sequential([
        keras.Input(shape=(SEQUENCE_LENGTH,), dtype="int64"),
        # Each word number becomes a learned vector. mask_zero skips padding.
        keras.layers.Embedding(vocabulary_size, EMBEDDING_SIZE, mask_zero=True),
        keras.layers.LSTM(LSTM_UNITS),  # reads the words in order
        keras.layers.Dropout(DROPOUT),  # reduces overfitting
        keras.layers.Dense(config.NUMBER_OF_CLASSES, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.002),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def prepare(table):
    """Fit the vocabulary on this table only and convert its text to numbers."""
    vectorizer = make_vectorizer(SEQUENCE_LENGTH)
    vectorizer.adapt(table["clean_text"].to_numpy())
    numbers = vectorizer(table["clean_text"].to_numpy()).numpy()
    return vectorizer, numbers


def plot_history(history):
    plt.figure(figsize=(8, 4))
    plt.plot(history["loss"], label="training loss")
    plt.plot(history["val_loss"], label="validation loss")
    plt.xlabel("epoch (starting at 0)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(config.REPORTS_DIR / "lstm_training.png", dpi=130)
    plt.close()


def main():
    keras.utils.set_random_seed(config.RANDOM_SEED)
    train, test, label_list = load_data()
    train_part, validation_part = split_train_validation(train)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    save_label_list(label_list, config.LABELS_FILE)

    # Step 1: use validation data to find how many epochs to train.
    vectorizer, x_train = prepare(train_part)
    x_validation = vectorizer(validation_part["clean_text"].to_numpy()).numpy()
    model = build_model(vectorizer.vocabulary_size())

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PATIENCE, restore_best_weights=True
    )
    history = model.fit(
        x_train, train_part["label_id"].to_numpy(),
        validation_data=(x_validation, validation_part["label_id"].to_numpy()),
        epochs=MAX_EPOCHS, batch_size=BATCH_SIZE,
        callbacks=[early_stopping], verbose=2,
    ).history
    plot_history(history)

    best_epochs = int(np.argmin(history["val_loss"])) + 1
    validation_predictions = model.predict(x_validation, verbose=0).argmax(axis=1)
    validation_macro_f1 = f1_score(
        validation_part["label_id"], validation_predictions, average="macro"
    )
    print("Best number of epochs:", best_epochs)
    print("Validation macro F1:", round(validation_macro_f1, 4))

    # Step 2: retrain on ALL training data, like the traditional models.
    keras.utils.set_random_seed(config.RANDOM_SEED)
    start = time.perf_counter()
    vectorizer, x_full = prepare(train)
    model = build_model(vectorizer.vocabulary_size())
    model.fit(x_full, train["label_id"].to_numpy(),
              epochs=best_epochs, batch_size=BATCH_SIZE, verbose=2)
    training_seconds = time.perf_counter() - start

    model.save(LSTM_MODEL_FILE)
    LSTM_SETTINGS_FILE.write_text(json.dumps({
        "sequence_length": SEQUENCE_LENGTH,
        "vocabulary": vectorizer.get_vocabulary(),
    }), encoding="utf-8")

    # Step 3: evaluate the RELOADED files, which proves that saving worked.
    saved_vectorizer, saved_model = load_lstm()

    def predict_ids(clean_texts):
        return lstm_probabilities(saved_vectorizer, saved_model, clean_texts).argmax(axis=1)

    result = evaluate_model("lstm", predict_ids, test, label_list,
                            training_seconds, validation_macro_f1)
    print("Vocabulary size:", vectorizer.vocabulary_size())
    for key, value in result.items():
        print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
