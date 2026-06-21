"""
Streamlit Web Application
English Profanity Detection System
COMP6885001 - Natural Language Processing, BINUS University
"""

import pickle
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # headless backend for server-side rendering

from preprocessing import preprocess
from rule_based import RuleBasedClassifier  # needed for pickle to find the class
from model_utils import predict_with_threshold, DEFAULT_THRESHOLD

try:
    from transformer_model import DistilBertWrapper
    _HAS_TRANSFORMER = True
except ImportError:
    _HAS_TRANSFORMER = False

st.set_page_config(page_title="Profanity Detection System", layout="wide")

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --color-primary: #1e3a5f;
  --color-danger: #c0392b;
  --color-danger-bg: #fdecea;
  --color-safe: #1e8449;
  --color-safe-bg: #eafaf1;
  --color-border: #d8dee4;
  --color-bg-soft: #f7f9fb;
  --color-text-muted: #5f6b7a;
  --color-text-dark: #1c2530;
}

html, body, [class*="css"]  { font-family: 'Inter', 'Segoe UI', sans-serif; }

.app-header { text-align: center; padding: 0.6rem 0 0.4rem 0; }
.app-header h1 { color: var(--color-primary); font-size: 2rem; font-weight: 700; margin-bottom: 0.2rem; }
.app-header p { color: var(--color-text-muted); font-size: 0.95rem; margin: 0; }

.text-panel {
  background: var(--color-bg-soft);
  color: var(--color-text-dark);
  border: 1px solid var(--color-border);
  border-radius: 10px;
  padding: 1rem 1.2rem;
  font-size: 1.02rem;
  line-height: 1.6;
}

.result-card { text-align: center; padding: 14px 10px; border-radius: 10px; border: 1px solid var(--color-border); background: white; }
.result-card .name { font-size: 0.8rem; color: var(--color-text-muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }
.result-card .label { font-size: 1.35rem; font-weight: 700; margin: 6px 0 2px 0; }
.result-card .conf { font-size: 0.85rem; color: var(--color-text-muted); }
.result-card.profane { background: var(--color-danger-bg); border-color: var(--color-danger); }
.result-card.profane .label { color: var(--color-danger); }
.result-card.safe { background: var(--color-safe-bg); border-color: var(--color-safe); }
.result-card.safe .label { color: var(--color-safe); }

mark.flag { background-color: var(--color-danger); color: white; padding: 1px 5px; border-radius: 4px; }
</style>
"""

MODEL_FILES = {
    "Multinomial Naive Bayes": "models/multinomial_naive_bayes.pkl",
    "SVM (LinearSVC)": "models/svm_linearsvc.pkl",
    "Logistic Regression": "models/logistic_regression.pkl",
}


@st.cache_resource
def load_models():
    with open("models/vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open("models/rule_based.pkl", "rb") as f:
        rb = pickle.load(f)

    models = {}
    for name, path in MODEL_FILES.items():
        try:
            with open(path, "rb") as f:
                models[name] = pickle.load(f)
        except FileNotFoundError:
            pass

    try:
        with open("models/thresholds.pkl", "rb") as f:
            thresholds = pickle.load(f)
    except FileNotFoundError:
        thresholds = {}

    if _HAS_TRANSFORMER:
        try:
            models["DistilBERT (Fine-tuned)"] = DistilBertWrapper.load()
        except Exception:
            pass

    return vectorizer, rb, models, thresholds


def predict_all(text: str, vectorizer, rb, models: dict, thresholds: dict):
    """Run prediction with all loaded models on a single text."""
    preprocessed = preprocess(text, normalizer=rb.canonicalize)
    tfidf_vec = vectorizer.transform([preprocessed])
    canon_text = [rb.canonicalize(text)]

    results = {}
    for name, model in models.items():
        thresh = thresholds.get(name, DEFAULT_THRESHOLD)
        model_input = canon_text if name == "DistilBERT (Fine-tuned)" else tfidf_vec
        pred, conf = predict_with_threshold(model, model_input, thresh)
        pred, conf = int(pred[0]), (float(conf[0]) if conf is not None else None)
        results[name] = {"label": "PROFANE" if pred else "SAFE", "prediction": pred, "confidence": conf}

    return results, preprocessed


def highlight_profane_words(text: str, rb):
    """Returns (highlighted_html, any_flagged)."""
    if rb.pattern is None:
        return text, False
    highlighted = rb.pattern.sub(lambda m: f'<mark class="flag">{m.group()}</mark>', text)
    return highlighted, ("<mark" in highlighted)


def render_card(name: str, label: str, prediction: int, confidence) -> str:
    state = "profane" if prediction == 1 else "safe"
    conf_text = f"Confidence: {confidence:.1%}" if confidence is not None else "No confidence score"
    return (
        f'<div class="result-card {state}">'
        f'<div class="name">{name}</div>'
        f'<div class="label">{label}</div>'
        f'<div class="conf">{conf_text}</div>'
        f"</div>"
    )


def render_sidebar(models: dict):
    with st.sidebar:
        st.markdown("### About")
        st.write(
            "Compares up to 4 classifiers (classical ML + a fine-tuned DistilBERT) "
            "for English profanity detection, including masked/leetspeak variants "
            "(e.g. f**k, sh1t). A regex word list also drives text highlighting."
        )
        st.markdown("### Models loaded")
        all_names = list(MODEL_FILES) + (["DistilBERT (Fine-tuned)"] if _HAS_TRANSFORMER else [])
        for name in all_names:
            status = "✓" if name in models else "unavailable"
            st.markdown(f"- {name} ({status})")
        st.markdown("---")
        st.caption("COMP6885001 — Natural Language Processing, BINUS University")


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="app-header"><h1>English Profanity Detection System</h1>'
        "<p>NLP Final Project &middot; Group 17, BINUS University 2025/2026</p></div>",
        unsafe_allow_html=True,
    )

    try:
        vectorizer, rb, models, thresholds = load_models()
    except FileNotFoundError:
        st.error("Models not found. Please run `python train_models.py` first.")
        st.stop()

    render_sidebar(models)

    tab1, tab2, tab3 = st.tabs(["Single Text", "Batch Analysis", "Model Comparison"])

    with tab1:
        st.subheader("Analyze a Single Text")
        user_text = st.text_area("Enter text to analyze:", placeholder="Type or paste your text here...", height=120)

        col1, col2 = st.columns([3, 1])
        with col1:
            selected_model = st.selectbox("Primary model:", ["All Models"] + list(models.keys()))
        with col2:
            st.write("")
            analyze_btn = st.button("Analyze", use_container_width=True, type="primary")

        if analyze_btn and user_text.strip():
            results, preprocessed = predict_all(user_text, vectorizer, rb, models, thresholds)

            st.markdown("**Highlighted text**")
            highlighted, flagged = highlight_profane_words(user_text, rb)
            st.markdown(f'<div class="text-panel">{highlighted}</div>', unsafe_allow_html=True)
            if not flagged:
                st.caption("No individual words matched the rule-based profanity list in this text.")

            with st.expander("Preprocessing steps"):
                st.write(f"**Cleaned & preprocessed:** `{preprocessed}`")

            st.markdown("**Classification results**")
            if selected_model == "All Models":
                cols = st.columns(len(results))
                for col, (name, res) in zip(cols, results.items()):
                    with col:
                        st.markdown(render_card(name, res["label"], res["prediction"], res["confidence"]), unsafe_allow_html=True)
            else:
                res = results[selected_model]
                card_html = render_card(selected_model, res["label"], res["prediction"], res["confidence"])
                st.markdown(f'<div style="max-width:300px;margin:auto;">{card_html}</div>', unsafe_allow_html=True)

        elif analyze_btn:
            st.warning("Please enter some text first.")

    with tab2:
        st.subheader("Batch Text Analysis")
        st.info("Enter one sentence per line. The app will classify each line.")

        batch_text = st.text_area("Paste multiple lines of text:", placeholder="Line 1\nLine 2\nLine 3...", height=200)
        batch_model = st.selectbox("Model for batch:", list(models.keys()), key="batch_model")
        batch_btn = st.button("Analyze Batch", type="primary")

        if batch_btn and batch_text.strip():
            lines = [l.strip() for l in batch_text.split("\n") if l.strip()]
            batch_results = []

            for line in lines:
                model = models[batch_model]
                thresh = thresholds.get(batch_model, DEFAULT_THRESHOLD)
                if batch_model == "DistilBERT (Fine-tuned)":
                    model_input = [rb.canonicalize(line)]
                else:
                    model_input = vectorizer.transform([preprocess(line, normalizer=rb.canonicalize)])
                pred_arr, conf_arr = predict_with_threshold(model, model_input, thresh)
                pred = int(pred_arr[0])
                conf = float(conf_arr[0]) if conf_arr is not None else None

                batch_results.append({
                    "Text": line,
                    "Result": "PROFANE" if pred else "SAFE",
                    "Confidence": f"{conf:.1%}" if conf is not None else "N/A",
                })

            result_df = pd.DataFrame(batch_results)
            total = len(result_df)
            profane_count = int((result_df["Result"] == "PROFANE").sum())
            safe_count = total - profane_count

            m1, m2, m3 = st.columns(3)
            m1.metric("Total lines", total)
            m2.metric("Profane", f"{profane_count} ({profane_count / total:.0%})")
            m3.metric("Safe", f"{safe_count} ({safe_count / total:.0%})")

            def color_result(val):
                return "color:#c0392b;font-weight:bold" if val == "PROFANE" else "color:#1e8449" if val == "SAFE" else ""

            st.dataframe(result_df.style.map(color_result, subset=["Result"]), use_container_width=True)

            counts = result_df["Result"].value_counts()
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.pie(counts, labels=counts.index, autopct="%1.1f%%",
                   colors=["#c0392b" if l == "PROFANE" else "#1e8449" for l in counts.index], startangle=90)
            ax.set_title("Classification Distribution")
            st.pyplot(fig)
            plt.close(fig)

            csv = result_df.to_csv(index=False)
            st.download_button("Download Results CSV", csv, "batch_results.csv", "text/csv")

    with tab3:
        st.subheader("Model Performance Comparison")
        try:
            comp_df = pd.read_csv("models/comparison_results.csv")
            st.dataframe(
                comp_df.style.highlight_max(subset=["Accuracy", "Precision", "Recall", "F1"], color="lightgreen"),
                use_container_width=True,
            )

            fig, ax = plt.subplots(figsize=(10, 5))
            metrics = ["Accuracy", "Precision", "Recall", "F1"]
            colors = ["#1e3a5f", "#2c5282", "#c0392b", "#1e8449"]
            x = list(range(len(comp_df)))
            width = 0.2

            for i, (metric, color) in enumerate(zip(metrics, colors)):
                offset = (i - 1.5) * width
                ax.bar([xi + offset for xi in x], comp_df[metric], width, label=metric, color=color, alpha=0.9)

            ax.set_xticks(x)
            ax.set_xticklabels(comp_df["Model"], rotation=20, ha="right", fontsize=9)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("Score")
            ax.set_title("Model Performance Comparison")
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)

        except FileNotFoundError:
            st.info("Run `python train_models.py` first to generate comparison results.")


if __name__ == "__main__":
    main()