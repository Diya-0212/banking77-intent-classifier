"""Load saved models for inference. Nothing in this file trains a model."""
import json

import numpy as np
from tensorflow import keras

from src import config

LSTM_MODEL_FILE = config.MODELS_DIR / "lstm.keras"
LSTM_SETTINGS_FILE = config.MODELS_DIR / "lstm_tokenizer.json"


def make_vectorizer(sequence_length, vocabulary=None):
    """Turns text into a fixed-length list of word numbers (0 is padding)."""
    return keras.layers.TextVectorization(
        output_mode="int",
        output_sequence_length=sequence_length,  # pads or cuts every query
        vocabulary=vocabulary,
    )


def load_lstm():
    """Return (vectorizer, model) rebuilt from the saved files."""
    settings = json.loads(LSTM_SETTINGS_FILE.read_text(encoding="utf-8"))
    vectorizer = make_vectorizer(settings["sequence_length"], settings["vocabulary"])
    model = keras.models.load_model(LSTM_MODEL_FILE)
    return vectorizer, model


def lstm_probabilities(vectorizer, model, clean_texts):
    """One row of 77 probabilities per cleaned query."""
    batches = []
    for start in range(0, len(clean_texts), 256):
        numbers = vectorizer(np.array(clean_texts[start:start + 256]))
        # predict_on_batch runs compiled code, far faster here than calling model(x).
        batches.append(model.predict_on_batch(numbers))
    return np.concatenate(batches)
