"""One prediction interface for all four models. Nothing here trains a model.

Run with: python -m src.predict "my card was declined"
"""
import json
import sys

import joblib
import numpy as np
from tensorflow import keras

from src import config
from src.intent_descriptions import INTENT_DESCRIPTIONS
from src.preprocessing import clean_text, load_label_list
from src.routing import route

LSTM_MODEL_FILE = config.MODELS_DIR / "lstm.keras"
LSTM_SETTINGS_FILE = config.MODELS_DIR / "lstm_tokenizer.json"
RESULTS_FILE = config.REPORTS_DIR / "results.json"

# Internal name -> name shown to people.
MODEL_NAMES = {
    "naive_bayes": "Multinomial Naive Bayes",
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Linear SVM",
    "lstm": "LSTM",
}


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


def load_models():
    """Load everything once. The app calls this a single time."""
    loaded = {"labels": load_label_list(config.LABELS_FILE), "lstm": load_lstm()}
    for name in MODEL_NAMES:
        if name != "lstm":
            loaded[name] = joblib.load(config.MODELS_DIR / f"{name}.joblib")
    return loaded


def default_model():
    """The model with the best VALIDATION macro F1 (the test set is not used)."""
    results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    return max(results, key=lambda name: results[name]["validation_macro_f1"])


def _scores(loaded, model_name, text):
    """Return (77 scores, score type) for one cleaned query."""
    if model_name == "lstm":
        vectorizer, model = loaded["lstm"]
        numbers = vectorizer(np.array([text])).numpy()
        # 0 is padding and 1 is an unknown word.
        if not (numbers > 1).any():
            raise ValueError("None of these words are known to the model.")
        return model.predict_on_batch(numbers)[0], "probability"

    pipeline = loaded[model_name]
    if pipeline[0].transform([text]).nnz == 0:
        raise ValueError("None of these words are known to the model.")

    if model_name == "linear_svm":
        # Distances from each class boundary. These are NOT probabilities.
        return pipeline.decision_function([text])[0], "decision score"

    return pipeline.predict_proba([text])[0], "probability"


def predict(loaded, model_name, text, top_n=3):
    """Return the top intents for one query, best first."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {model_name}")

    text = clean_text(text)
    if not text:
        raise ValueError("Please enter a question.")

    scores, score_type = _scores(loaded, model_name, text)
    best_ids = np.argsort(scores)[::-1][:top_n]

    predictions = []
    for label_id in best_ids:
        intent = loaded["labels"][label_id]
        predictions.append({
            "intent": intent,
            "description": INTENT_DESCRIPTIONS[intent],
            "department": route(intent),
            "score": float(scores[label_id]),
            "score_type": score_type,
        })
    return predictions


def main():
    if len(sys.argv) != 2:
        print('Usage: python -m src.predict "your question"')
        return

    loaded = load_models()
    for model_name, display_name in MODEL_NAMES.items():
        print(f"\n{display_name}")
        try:
            for item in predict(loaded, model_name, sys.argv[1]):
                print(f"  {item['intent']:45s} {item['score']:7.3f} "
                      f"({item['score_type']})  -> {item['department']}")
        except ValueError as error:
            print(" ", error)


if __name__ == "__main__":
    main()
