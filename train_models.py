"""
Trains and compares Naive Bayes, SVM, and Logistic Regression — the three
highest-accuracy classical models from prior runs. Rule-Based regex and
Random Forest are excluded here (kept only for text highlighting / dropped
for weak F1); DistilBERT is trained separately by train_transformer.py.
"""

import os
import pickle
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)
from sklearn.utils.class_weight import compute_class_weight

from preprocessing import preprocess
from rule_based import RuleBasedClassifier
from model_utils import best_threshold, predict_with_threshold

DATASET_PATH = "data/dataset_binary.csv"
WORDS_PATH = "data/offensive_words.txt"
MODEL_DIR = "models"
DROPPED_MODELS = {"Rule-Based (RegEx)", "Random Forest"}
os.makedirs(MODEL_DIR, exist_ok=True)


def evaluate(name: str, y_true, y_pred) -> dict:
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print(f"\n{name}")
    print(f"  Accuracy={acc:.4f}  Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}")
    print(f"  Confusion matrix:\n{confusion_matrix(y_true, y_pred)}")
    print(classification_report(y_true, y_pred, target_names=["safe", "offensive"], zero_division=0))

    return {"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1}


def main():
    print("Loading dataset...")
    if not os.path.exists(DATASET_PATH):
        print(f"Dataset not found at {DATASET_PATH}. Run data_preparation.py first.")
        return

    df = pd.read_csv(DATASET_PATH)

    if os.path.exists(WORDS_PATH):
        with open(WORDS_PATH) as f:
            offensive_words = [w.strip() for w in f if w.strip()]
    else:
        print("Offensive word list not found, rule-based model will use an empty list.")
        offensive_words = []

    rb = RuleBasedClassifier(offensive_words)

    # Canonicalize masked/leetspeak profanity (e.g. f**k -> fuck) before
    # feature extraction, so the ML models can learn these forms too —
    # not just the regex baseline, which matches on raw text separately.
    df["text_clean"] = df["text"].apply(lambda t: preprocess(t, normalizer=rb.canonicalize))
    X = np.array(df["text_clean"], dtype=str)
    y = np.array(df["label"], dtype=int)
    print(f"Total samples: {len(df)} | Offensive: {y.sum()} | Safe: {(y == 0).sum()}")

    # Split on indices (not the arrays directly) so the original,
    # unpreprocessed text stays aligned with the test rows used to
    # evaluate the rule-based baseline.
    indices = np.arange(len(df))
    idx_trainval, idx_test = train_test_split(indices, test_size=0.10, random_state=42, stratify=y)
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=0.1111, random_state=42, stratify=y[idx_trainval]
    )
    X_train, X_val, X_test = X[idx_train], X[idx_val], X[idx_test]
    y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]
    print(f"Train: {len(idx_train)} | Val: {len(idx_val)} | Test: {len(idx_test)}")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True, min_df=2)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)
    X_test_tfidf = vectorizer.transform(X_test)

    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    print(f"Class weights: {dict(zip(np.unique(y_train), weights))}")

    results = []
    thresholds = {}

    def train_and_score(name, model):
        """Fit, pick the validation-optimal decision threshold (since
        class_weight='balanced' skews predict_proba's default 0.5 cutoff
        toward the minority class), then score on the untouched test set."""
        model.fit(X_train_tfidf, y_train)
        val_proba = model.predict_proba(X_val_tfidf)[:, 1]
        thresh = best_threshold(y_val, val_proba)
        thresholds[name] = thresh
        test_pred, _ = predict_with_threshold(model, X_test_tfidf, thresh)
        print(f"  Tuned decision threshold: {thresh:.2f}")
        results.append(evaluate(name, y_test, test_pred))
        return model

    print("\nTraining Multinomial Naive Bayes...")
    mnb = train_and_score("Multinomial Naive Bayes", MultinomialNB(alpha=0.1))
    cv = cross_val_score(mnb, X_train_tfidf, y_train, cv=5, scoring="f1")
    print(f"  5-fold CV F1: {cv.mean():.4f} +/- {cv.std():.4f}")

    print("\nTraining SVM (LinearSVC)...")
    base_svm = LinearSVC(C=1.0, class_weight="balanced", max_iter=2000, random_state=42)
    svm = train_and_score("SVM (LinearSVC)", CalibratedClassifierCV(base_svm, cv=5))
    cv = cross_val_score(base_svm, X_train_tfidf, y_train, cv=5, scoring="f1")
    print(f"  5-fold CV F1: {cv.mean():.4f} +/- {cv.std():.4f}")

    print("\nTraining Logistic Regression...")
    lr = train_and_score(
        "Logistic Regression",
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=42),
    )
    cv = cross_val_score(lr, X_train_tfidf, y_train, cv=5, scoring="f1")
    print(f"  5-fold CV F1: {cv.mean():.4f} +/- {cv.std():.4f}")

    results_df = pd.DataFrame(results)
    comp_path = f"{MODEL_DIR}/comparison_results.csv"
    if os.path.exists(comp_path):
        old_df = pd.read_csv(comp_path)
        old_df = old_df[~old_df["Model"].isin(set(results_df["Model"]) | DROPPED_MODELS)]
        results_df = pd.concat([old_df, results_df], ignore_index=True)
    print("\nComparison:\n", results_df.to_string(index=False))
    results_df.to_csv(comp_path, index=False)

    ml_results = [r for r in results if r["Model"] not in DROPPED_MODELS]
    best = max(ml_results, key=lambda r: r["F1"])
    print(f"\nBest model: {best['Model']} (F1={best['F1']:.4f})")

    model_map = {
        "Multinomial Naive Bayes": mnb,
        "SVM (LinearSVC)": svm,
        "Logistic Regression": lr,
    }

    with open(f"{MODEL_DIR}/best_model.pkl", "wb") as f:
        pickle.dump(model_map[best["Model"]], f)
    with open(f"{MODEL_DIR}/vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open(f"{MODEL_DIR}/rule_based.pkl", "wb") as f:
        pickle.dump(rb, f)

    thresholds_path = f"{MODEL_DIR}/thresholds.pkl"
    saved_thresholds = {}
    if os.path.exists(thresholds_path):
        with open(thresholds_path, "rb") as f:
            saved_thresholds = pickle.load(f)
    for name in DROPPED_MODELS:
        saved_thresholds.pop(name, None)
    saved_thresholds.update(thresholds)
    with open(thresholds_path, "wb") as f:
        pickle.dump(saved_thresholds, f)

    for name, mdl in model_map.items():
        fname = name.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".pkl"
        with open(f"{MODEL_DIR}/{fname}", "wb") as f:
            pickle.dump(mdl, f)

    print(f"\nSaved to '{MODEL_DIR}/'. Run train_transformer.py (if not already) then: streamlit run app.py")


if __name__ == "__main__":
    main()