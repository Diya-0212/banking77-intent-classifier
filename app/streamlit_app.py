"""Web app. Run from the project folder: streamlit run app/streamlit_app.py"""
import json
import logging
import sys
import time
from pathlib import Path

import altair as alt  # installed together with Streamlit
import pandas as pd
import streamlit as st

# Streamlit puts app/ on the import path, so add the project folder for "src".
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.predict import (  # noqa: E402
    MODEL_NAMES,
    RESULTS_FILE,
    default_model,
    load_models,
    predict,
)

logger = logging.getLogger("banking77")
if not logger.handlers:  # the script reruns often; add the handler only once
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@st.cache_resource(show_spinner="Loading models...")
def get_models():
    """Runs once per server process; later reruns reuse the same objects."""
    logger.info("Loading models")
    loaded = load_models()
    # One warm-up prediction each, so the first user does not wait longer.
    for name in MODEL_NAMES:
        predict(loaded, name, "my card was declined")
    logger.info("Models ready")
    return loaded


def readable(intent):
    """card_arrival -> Card arrival. Display only; the label itself is unchanged."""
    words = intent.replace("_", " ").rstrip("?")
    return words[0].upper() + words[1:]


def show_results(results, model_name, latency_ms):
    best = results[0]
    is_probability = best["score_type"] == "probability"
    score_name = "Probability" if is_probability else "Decision score"

    def shown(score):
        return f"{score:.1%}" if is_probability else f"{score:.3f}"

    with st.container(border=True):
        st.caption("PREDICTED INTENT")
        st.header(readable(best["intent"]))
        st.code(best["intent"], language=None)
        st.write(best["description"])
        st.info(f"**Suggested department: {best['department']}**  \n"
                "Chosen by a fixed routing rule, not by the model.")

    first, second, third = st.columns(3)
    first.metric(f"Top {score_name.lower()}", shown(best["score"]), border=True)
    second.metric("Model", MODEL_NAMES[model_name], border=True)
    third.metric("Inference latency", f"{latency_ms:.1f} ms", border=True)

    st.subheader("Top 3 predictions")
    for rank, item in enumerate(results, start=1):
        with st.container(border=True):
            left, right = st.columns([3, 1])
            left.markdown(f"**{rank}. {readable(item['intent'])}**")
            left.caption(item["description"])
            right.metric(score_name, shown(item["score"]))
            if is_probability:  # a bar of the true value; nothing is rescaled
                left.progress(min(max(item["score"], 0.0), 1.0))

    if is_probability:
        st.caption("These are the model's probabilities across all 77 intents. "
                   )
    else:
        st.caption("Decision scores only rank the intents: higher ranks first. "
                   "They are not percentages or probabilities, and can be negative.")


def prediction_tab(loaded):
    st.subheader("Classify a customer query")
    st.info("This is a closed-set classifier trained on 77 banking intents. "
            )

    names = list(MODEL_NAMES)
    with st.form("query_form"):
        text = st.text_area("Customer query", max_chars=500,
                            placeholder="For example: my card has not arrived yet")
        model_name = st.selectbox("Model", names, index=names.index(default_model()),
                                  format_func=MODEL_NAMES.get)
        submitted = st.form_submit_button("Predict", type="primary")

    if not submitted:
        return

    start = time.perf_counter()
    try:
        results = predict(loaded, model_name, text)
    except ValueError as error:
        logger.warning("Rejected input: model=%s reason=%s", model_name, error)
        st.warning(str(error))
        return
    except Exception:
        logger.exception("Prediction failed: model=%s", model_name)
        st.error("Prediction failed. Check the application logs.")
        return

    latency_ms = (time.perf_counter() - start) * 1000
    best = results[0]
    # The query itself is not logged: it may contain personal banking details.
    logger.info("model=%s intent=%s characters=%d latency_ms=%.2f",
                model_name, best["intent"], len(text), latency_ms)

    show_results(results, model_name, latency_ms)


def score_chart(table, column, title, number_format, zoom):
    """One value per model. The selected model is drawn in a stronger colour.

    Scores use dots on a zoomed axis so small gaps are visible. Times use bars
    that start at zero.
    """
    base = alt.Chart(table).encode(
        y=alt.Y("Model:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X(f"{column}:Q", title=None,
                scale=alt.Scale(zero=not zoom, padding=40 if zoom else 0,
                                nice=True)),
        color=alt.Color("Selected:N", legend=None,
                        scale=alt.Scale(domain=[True, False],
                                        range=["#1f77b4", "#9aa5b1"])),
        tooltip=["Model", alt.Tooltip(f"{column}:Q", format=number_format)],
    )
    mark = base.mark_circle(size=220, opacity=1) if zoom else base.mark_bar()
    labels = base.mark_text(align="left", dx=10).encode(
        text=alt.Text(f"{column}:Q", format=number_format))
    st.markdown(f"**{title}**")
    st.altair_chart((mark + labels).properties(height=170))


def selection_explanation(table, best):
    """Sentences built from results.json, so they stay true after retraining."""
    chosen = table.loc[best]
    runner_up = table.drop(best)["validation_macro_f1"].idxmax()
    gap = chosen["validation_macro_f1"] - table.loc[runner_up, "validation_macro_f1"]
    top_test = table["macro_f1"].idxmax()

    lines = [
        f"- **Why selected:** highest validation macro F1 "
        f"({chosen['validation_macro_f1']:.4f}), ahead of "
        f"{MODEL_NAMES[runner_up]} by {gap:.4f}. The test set was not used to choose."
    ]
    if gap < 0.01:
        lines.append("- **Close call:** that margin is very small, so treat the "
                     "two models as comparable.")
    if top_test != best:
        lines.append(
            f"- **Trade-off:** {MODEL_NAMES[top_test]} scored higher on the test set "
            f"(macro F1 {table.loc[top_test, 'macro_f1']:.4f} against "
            f"{chosen['macro_f1']:.4f}).")
    else:
        lines.append("- **Test result:** it also has the highest test macro F1.")
    lines.append(
        f"- **Speed:** median latency {chosen['latency_median_ms']:.2f} ms, "
        f"training time {chosen['training_seconds']:.1f} s.")
    if best == "linear_svm":
        lines.append("- **Limitation:** it gives ranking scores rather than "
                     "probabilities.")
    return "\n".join(lines)


def comparison_tab():
    results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    table = pd.DataFrame(results).transpose().astype(float)
    best = default_model()

    st.subheader(f"Selected model: {MODEL_NAMES[best]}")
    st.caption("Selection rule: best validation macro F1.")
    cards = st.columns(4)
    for card, (label, column) in zip(cards, [
            ("Validation macro F1", "validation_macro_f1"),
            ("Test macro F1", "macro_f1"),
            ("Test accuracy", "accuracy")]):
        card.metric(label, f"{table.loc[best, column]:.1%}", border=True)
    cards[3].metric("Median latency",
                    f"{table.loc[best, 'latency_median_ms']:.2f} ms", border=True)

    with st.container(border=True):
        st.markdown(selection_explanation(table, best))

    columns = {
        "validation_macro_f1": "Validation macro F1",
        "accuracy": "Accuracy",
        "macro_precision": "Macro precision",
        "macro_recall": "Macro recall",
        "macro_f1": "Macro F1",
        "weighted_f1": "Weighted F1",
        "training_seconds": "Training (s)",
        "latency_median_ms": "Median latency (ms)",
        "latency_p95_ms": "p95 latency (ms)",
    }
    ordered = table.sort_values("macro_f1", ascending=False)
    shown = ordered[list(columns)].rename(columns=columns)
    shown.insert(0, "Model", [MODEL_NAMES[name] for name in ordered.index])
    shown.insert(1, "Status", ["✓ Selected" if name == best else ""
                               for name in ordered.index])

    st.subheader("All metrics")
    formats = {
        label: st.column_config.NumberColumn(
            format="%.4f" if "F1" in label or label in
            ("Accuracy", "Macro precision", "Macro recall") else "%.2f")
        for label in columns.values()
    }
    st.dataframe(shown, hide_index=True, column_config=formats)
    st.caption("Sorted by test macro F1. Scores are fractions of 1. Macro and "
               "weighted F1 match because every intent has 40 test queries. "
               "Times were measured on the machine that ran the evaluation.")

    chart_data = table.assign(Model=[MODEL_NAMES[name] for name in table.index],
                              Selected=table.index == best)

    st.subheader("Test performance")
    st.caption("The axes are zoomed and do not start at zero, "
               "so compare the printed values too.")
    score_chart(chart_data, "macro_f1", "Macro F1", ".2%", zoom=True)
    left, right = st.columns(2)
    with left:
        score_chart(chart_data, "accuracy", "Accuracy", ".2%", zoom=True)
    with right:
        score_chart(chart_data, "weighted_f1", "Weighted F1", ".2%", zoom=True)

    st.subheader("Cost")
    left, middle, right = st.columns(3)
    with left:
        score_chart(chart_data, "training_seconds", "Training time (s)", ".2f", False)
    with middle:
        score_chart(chart_data, "latency_median_ms", "Median latency (ms)", ".2f", False)
    with right:
        score_chart(chart_data, "latency_p95_ms", "p95 latency (ms)", ".2f", False)


def information_tab():
    with st.container(border=True):
        st.subheader("Problem statement")
        st.write("Banks receive many customer messages. This project classifies each "
                 "message into one of 77 intents, then suggests a department using "
                 "fixed rules.")

    st.subheader("Dataset: Banking77 (PolyAI, CC BY 4.0)")
    first, second, third = st.columns(3)
    first.metric("Training queries", "10,003", border=True)
    second.metric("Test queries", "3,080", border=True)
    third.metric("Intents", "77", border=True)
    st.caption("Training classes are imbalanced; the test set has 40 per intent.")

    st.subheader("ML pipeline")
    st.graphviz_chart("""
        digraph { rankdir=LR; node [shape=box, style=rounded];
          "Customer query" -> "Light cleaning";
          "Light cleaning" -> "TF-IDF" -> "NB / LR / SVM" -> "Top 3 intents";
          "Light cleaning" -> "Word numbers + padding" -> "Embedding + LSTM"
              -> "Top 3 intents";
          "Top 3 intents" -> "Department rule"; }
    """)

    st.subheader("Four models")
    models_info = [
        ("Multinomial Naive Bayes", "Combines word likelihoods for each intent, "
         "treating words as independent."),
        ("Logistic Regression", "One multinomial model on TF-IDF features, with "
         "softmax over 77 intents."),
        ("Linear SVM", "77 one-vs-rest linear boundaries on TF-IDF features."),
        ("LSTM", "Learns word embeddings and reads words in order, ending in a "
         "77-way softmax."),
    ]
    cells = st.columns(2) + st.columns(2)
    for cell, (name, explanation) in zip(cells, models_info):
        with cell.container(border=True):
            st.markdown(f"**{name}**")
            st.write(explanation)


st.set_page_config(page_title="Banking query classifier", page_icon="🏦",
                   layout="wide")
st.title("🏦 Banking Query Classification and Routing")
st.caption("An end-to-end NLP project: 77 intents, four models, CPU inference.")

try:
    models = get_models()
except Exception:
    logger.exception("Could not load models")
    st.error("Models could not be loaded. Run the training scripts, then restart.")
    st.stop()

predict_page, compare_page, info_page = st.tabs(
    ["Query prediction", "Model comparison", "Project information"]
)
# The page is wide for the metrics table; the other tabs use a centred column.
with predict_page:
    with st.columns([1, 3, 1])[1]:
        prediction_tab(models)
with compare_page:
    comparison_tab()
with info_page:
    with st.columns([1, 3, 1])[1]:
        information_tab()
