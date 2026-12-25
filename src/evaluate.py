"""Evaluation shared by all models (the LSTM will reuse it in Stage 3)."""
import json
import time

import matplotlib
matplotlib.use("Agg")  # draw charts into files, without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src import config
from src.preprocessing import clean_text

RESULTS_FILE = config.REPORTS_DIR / "results.json"


def measure_latency(predict_function, raw_texts):
    """Time one query at a time, including cleaning, in milliseconds."""
    predict_function([clean_text(raw_texts[0])])  # warm-up, not timed

    times = []
    for text in raw_texts:
        start = time.perf_counter()
        predict_function([clean_text(text)])
        times.append((time.perf_counter() - start) * 1000)

    return float(np.median(times)), float(np.percentile(times, 95))


def most_confused_pairs(matrix, label_list, how_many=10):
    """Largest off-diagonal cells: (true intent, predicted intent, count)."""
    pairs = []
    for true_id, row in enumerate(matrix):
        for predicted_id, count in enumerate(row):
            if true_id != predicted_id and count > 0:
                pairs.append((label_list[true_id], label_list[predicted_id], int(count)))

    pairs.sort(key=lambda pair: pair[2], reverse=True)
    return pairs[:how_many]


def plot_confused_intents(matrix, label_list, path, how_many=15):
    """A readable part of the 77x77 matrix: the intents with the most errors."""
    errors = matrix.sum(axis=1) - matrix.diagonal()
    chosen = np.argsort(errors)[::-1][:how_many]
    small = matrix[np.ix_(chosen, chosen)]
    names = [label_list[i] for i in chosen]

    plt.figure(figsize=(11, 9))
    plt.imshow(small, cmap="Blues")
    plt.colorbar(label="queries")
    plt.xticks(range(how_many), names, rotation=90, fontsize=8)
    plt.yticks(range(how_many), names, fontsize=8)
    plt.xlabel("Predicted intent")
    plt.ylabel("True intent")
    plt.title("The 15 intents with the most errors")
    for row in range(how_many):
        for column in range(how_many):
            if small[row, column] > 0:
                colour = "white" if small[row, column] > small.max() / 2 else "black"
                plt.text(column, row, small[row, column], ha="center",
                         va="center", fontsize=7, color=colour)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def evaluate_model(model_name, predict_function, test, label_list,
                   training_seconds, validation_macro_f1):
    """Score one model on the official test set and save the results.

    predict_function takes a list of cleaned texts and returns label ids.
    """
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    true_ids = test["label_id"].to_numpy()
    predicted_ids = predict_function(test["clean_text"].tolist())
    all_ids = list(range(len(label_list)))

    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        true_ids, predicted_ids, labels=all_ids, average="macro", zero_division=0
    )
    median_ms, p95_ms = measure_latency(predict_function, test["text"].tolist()[:200])

    result = {
        "validation_macro_f1": float(validation_macro_f1),
        "accuracy": float(accuracy_score(true_ids, predicted_ids)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(f1_score(true_ids, predicted_ids, average="weighted")),
        "training_seconds": float(training_seconds),
        "latency_median_ms": median_ms,
        "latency_p95_ms": p95_ms,
    }

    # Keep earlier models' results and add or replace this one.
    results = {}
    if RESULTS_FILE.exists():
        results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    results[model_name] = result
    RESULTS_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")

    matrix = confusion_matrix(true_ids, predicted_ids, labels=all_ids)
    pd.DataFrame(matrix, index=label_list, columns=label_list).to_csv(
        config.REPORTS_DIR / f"{model_name}_confusion_matrix.csv"
    )
    pd.DataFrame(
        most_confused_pairs(matrix, label_list),
        columns=["true_intent", "predicted_intent", "count"],
    ).to_csv(config.REPORTS_DIR / f"{model_name}_confused_pairs.csv", index=False)

    report = classification_report(
        true_ids, predicted_ids, labels=all_ids, target_names=label_list,
        output_dict=True, zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(
        config.REPORTS_DIR / f"{model_name}_classification_report.csv"
    )
    plot_confused_intents(
        matrix, label_list, config.REPORTS_DIR / f"{model_name}_confusion.png"
    )
    return result


def compare_models():
    """Build a comparison table and chart from results.json."""
    results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    table = pd.DataFrame(results).transpose()
    table = table.sort_values("validation_macro_f1", ascending=False)
    table.to_csv(config.REPORTS_DIR / "model_comparison.csv", index_label="model")

    table[["accuracy", "macro_f1", "weighted_f1"]].plot(kind="bar", figsize=(9, 5))
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.title("Test set scores")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(config.REPORTS_DIR / "model_comparison.png", dpi=130)
    plt.close()

    print(table[["validation_macro_f1", "accuracy", "macro_f1",
                 "training_seconds", "latency_median_ms"]].round(4).to_string())


if __name__ == "__main__":
    compare_models()
