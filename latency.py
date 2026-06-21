import pickle, time
import numpy as np
import pandas as pd
from preprocessing import preprocess
from rule_based import RuleBasedClassifier
from transformer_model import DistilBertWrapper
from model_utils import predict_with_threshold

df = pd.read_csv("data/dataset_binary.csv").sample(200, random_state=42)
texts = df["text"].tolist()

with open("models/rule_based.pkl", "rb") as f: rb = pickle.load(f)
with open("models/vectorizer.pkl", "rb") as f: vectorizer = pickle.load(f)
with open("models/thresholds.pkl", "rb") as f: thresholds = pickle.load(f)

# Force NLTK's lazy-loaded Punkt tokenizer and WordNet corpus into memory
# before timing starts, so this one-time cost isn't charged to whichever
# model happens to run first.
_ = [preprocess(t, normalizer=rb.canonicalize) for t in texts[:5]]

model_files = {
    "Multinomial Naive Bayes": "models/multinomial_naive_bayes.pkl",
    "SVM (LinearSVC)": "models/svm_linearsvc.pkl",
    "Logistic Regression": "models/logistic_regression.pkl",
}

def time_it(fn, n=5):
    fn()  # untimed warm-up
    times = []
    for _ in range(n):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) / len(texts) * 1000)
    return np.mean(times)

for name, path in model_files.items():
    with open(path, "rb") as f: model = pickle.load(f)
    thresh = thresholds.get(name, 0.5)
    def run():
        X = vectorizer.transform([preprocess(t, normalizer=rb.canonicalize) for t in texts])
        predict_with_threshold(model, X, thresh)
    print(f"{name}: {time_it(run):.4f} ms/sample")

try:
    distilbert = DistilBertWrapper.load()
    thresh = thresholds.get("DistilBERT (Fine-tuned)", 0.5)
    def run_db():
        canon = [rb.canonicalize(t) for t in texts]
        predict_with_threshold(distilbert, canon, thresh)
    print(f"DistilBERT (Fine-tuned): {time_it(run_db):.4f} ms/sample")
except Exception as e:
    print(f"DistilBERT timing skipped: {e}")