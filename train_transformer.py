"""
Fine-tunes DistilBERT for profanity detection and adds it to the model
comparison alongside the classical ML pipeline (identical train/val/test
split, identical metrics). CPU fine-tuning of the full dataset is too slow
for a laptop, so training defaults to a stratified sample — raise
TRAIN_SAMPLE_SIZE if you have a GPU or run this on Colab.
"""

import os
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer

from rule_based import RuleBasedClassifier
from model_utils import best_threshold, predict_with_threshold
from transformer_model import DistilBertWrapper, MODEL_NAME, MODEL_DIR, MAX_LENGTH

DATASET_PATH = "data/dataset_binary.csv"
WORDS_PATH = "data/offensive_words.txt"
TRAIN_SAMPLE_SIZE = 12000


class TextDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def main():
    if not os.path.exists(DATASET_PATH):
        print(f"Dataset not found at {DATASET_PATH}. Run data_preparation.py first.")
        return

    df = pd.read_csv(DATASET_PATH)
    y = np.array(df["label"], dtype=int)

    offensive_words = []
    if os.path.exists(WORDS_PATH):
        with open(WORDS_PATH) as f:
            offensive_words = [w.strip() for w in f if w.strip()]
    rb = RuleBasedClassifier(offensive_words)

    # Identical split to train_models.py so every model is compared on the
    # same held-out test set.
    indices = np.arange(len(df))
    idx_trainval, idx_test = train_test_split(indices, test_size=0.10, random_state=42, stratify=y)
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=0.1111, random_state=42, stratify=y[idx_trainval]
    )

    if len(idx_train) > TRAIN_SAMPLE_SIZE:
        idx_train, _ = train_test_split(
            idx_train, train_size=TRAIN_SAMPLE_SIZE, random_state=42, stratify=y[idx_train]
        )
        print(f"Subsampled training set to {TRAIN_SAMPLE_SIZE} rows (CPU-feasible fine-tuning).")

    # Canonicalize masked/leetspeak profanity, same as the classical
    # pipeline, but skip stopword removal/lemmatization -- a transformer
    # relies on that context, unlike TF-IDF.
    texts = df["text"].apply(rb.canonicalize).values
    X_train, X_val, X_test = texts[idx_train], texts[idx_val], texts[idx_test]
    y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_enc = tokenizer(list(X_train), padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    train_ds = TextDataset(train_enc, y_train)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    args = TrainingArguments(
        output_dir="distilbert_checkpoints",
        num_train_epochs=3,
        per_device_train_batch_size=16,
        learning_rate=2e-5,
        logging_steps=50,
        save_strategy="no",
        report_to="none",
    )
    Trainer(model=model, args=args, train_dataset=train_ds).train()

    wrapper = DistilBertWrapper(model, tokenizer)
    val_proba = wrapper.predict_proba(list(X_val))[:, 1]
    thresh = best_threshold(y_val, val_proba)
    test_pred, _ = predict_with_threshold(wrapper, list(X_test), thresh)

    acc = accuracy_score(y_test, test_pred)
    prec = precision_score(y_test, test_pred, zero_division=0)
    rec = recall_score(y_test, test_pred, zero_division=0)
    f1 = f1_score(y_test, test_pred, zero_division=0)
    print(f"\nDistilBERT (Fine-tuned)  Accuracy={acc:.4f}  Precision={prec:.4f}  "
          f"Recall={rec:.4f}  F1={f1:.4f}  threshold={thresh:.2f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    comp_path = "models/comparison_results.csv"
    result = {"Model": "DistilBERT (Fine-tuned)", "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1}
    if os.path.exists(comp_path):
        comp_df = pd.read_csv(comp_path)
        comp_df = comp_df[comp_df["Model"] != "DistilBERT (Fine-tuned)"]
        comp_df = pd.concat([comp_df, pd.DataFrame([result])], ignore_index=True)
    else:
        comp_df = pd.DataFrame([result])
    comp_df.to_csv(comp_path, index=False)

    thresholds_path = "models/thresholds.pkl"
    thresholds = {}
    if os.path.exists(thresholds_path):
        with open(thresholds_path, "rb") as f:
            thresholds = pickle.load(f)
    thresholds["DistilBERT (Fine-tuned)"] = thresh
    with open(thresholds_path, "wb") as f:
        pickle.dump(thresholds, f)

    print(f"Saved model to '{MODEL_DIR}/', updated {comp_path} and {thresholds_path}.")


if __name__ == "__main__":
    main()