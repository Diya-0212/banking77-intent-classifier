"""Train the three traditional models. Run with: python -m src.train_ml"""
import time

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src import config
from src.data_loader import load_data, split_train_validation
from src.evaluate import evaluate_model
from src.preprocessing import save_label_list

NGRAM_CHOICES = [(1, 1), (1, 2)]  # single words, or single words and word pairs


def make_classifier(model_name, setting):
    """setting is alpha (smoothing or regularisation), except C for the SVM."""
    if model_name == "naive_bayes":
        return MultinomialNB(alpha=setting)
    if model_name == "logistic_regression":
        return LogisticRegression(alpha=1.0 / setting, max_iter=2000, random_state=config.RANDOM_SEED)
    return LinearSVC(C=setting, random_state=config.RANDOM_SEED)


SETTINGS = {
    "naive_bayes": [0.01, 0.05, 0.1, 0.5, 1.0],
    "logistic_regression": [1.0, 0.1, 0.03],
    "linear_svm": [0.1, 0.5, 1.0],
}


def make_pipeline(model_name, ngram_range, setting):
    """TF-IDF and classifier together, so they are saved and used as one object."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=ngram_range, sublinear_tf=True)),
        ("classifier", make_classifier(model_name, setting)),
    ])


def choose_settings(model_name, train_part, validation_part):
    """Try each combination and keep the best validation macro F1."""
    best_score = -1
    best_choice = None

    for ngram_range in NGRAM_CHOICES:
        for setting in SETTINGS[model_name]:
            pipeline = make_pipeline(model_name, ngram_range, setting)
            # The vocabulary and IDF values come from train_part only.
            pipeline.fit(train_part["clean_text"], train_part["label_id"])
            predicted = pipeline.predict(validation_part["clean_text"])
            score = f1_score(validation_part["label_id"], predicted, average="macro")

            if score > best_score:
                best_score = score
                best_choice = (ngram_range, setting)

    return best_choice, best_score


def main():
    train, test, label_list = load_data()
    train_part, validation_part = split_train_validation(train)
    save_label_list(label_list, config.LABELS_FILE)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for model_name in SETTINGS:
        print(f"\n{model_name}")
        (ngram_range, setting), validation_score = choose_settings(
            model_name, train_part, validation_part
        )
        print(f"  chosen: ngram_range={ngram_range}, setting={setting}")

        # Refit the chosen settings on all official training data.
        pipeline = make_pipeline(model_name, ngram_range, setting)
        start = time.perf_counter()
        pipeline.fit(train["clean_text"], train["label_id"])
        training_seconds = time.perf_counter() - start

        joblib.dump(pipeline, config.MODELS_DIR / f"{model_name}.joblib")

        result = evaluate_model(model_name, pipeline.predict, test, label_list,
                                training_seconds, validation_score)
        for key, value in result.items():
            print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
