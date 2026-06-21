import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score
from preprocessing import preprocess

df = pd.read_csv("data/dataset_binary.csv")
with open("models/rule_based.pkl", "rb") as f:
    rb = pickle.load(f)
with open("models/vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)
with open("models/thresholds.pkl", "rb") as f:
    thresholds = pickle.load(f)

y = np.array(df["label"], dtype=int)
indices = np.arange(len(df))
idx_trainval, idx_test = train_test_split(indices, test_size=0.10, random_state=42, stratify=y)
test_text, test_label = df["text"].values[idx_test], y[idx_test]

mask = np.array([rb.canonicalize(t) != t for t in test_text]) & (test_label == 1)
masked_text, masked_label = test_text[mask], test_label[mask]
print(f"Masked-profanity subset size: {mask.sum()}")

model_files = {
    "Multinomial Naive Bayes": "models/multinomial_naive_bayes.pkl",
    "SVM (LinearSVC)": "models/svm_linearsvc.pkl",
    "Logistic Regression": "models/logistic_regression.pkl",
}
for name, path in model_files.items():
    with open(path, "rb") as f:
        model = pickle.load(f)
    thresh = thresholds.get(name, 0.5)
    for label, normalizer in [("with-canon", rb.canonicalize), ("without-canon", None)]:
        X = vectorizer.transform([preprocess(t, normalizer=normalizer) for t in masked_text])
        proba = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None
        pred = (proba >= thresh).astype(int) if proba is not None else model.predict(X)
        print(f"{name} ({label}): acc={accuracy_score(masked_label, pred):.4f} "
              f"recall={recall_score(masked_label, pred):.4f}")