"""Sklearn-style wrapper around a fine-tuned Hugging Face classifier, so it
drops into the same `models` dict / predict_with_threshold() used by the
classical ML pipeline without changing that interface."""

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "distilbert-base-uncased"
MODEL_DIR = "models/distilbert"
MAX_LENGTH = 64


class DistilBertWrapper:
    def __init__(self, model, tokenizer, device=None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    @classmethod
    def load(cls, path: str = MODEL_DIR):
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path)
        return cls(model, tokenizer)

    def predict_proba(self, texts, batch_size: int = 32) -> np.ndarray:
        texts = list(texts)
        all_probs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = self.tokenizer(batch, padding=True, truncation=True,
                                  max_length=MAX_LENGTH, return_tensors="pt").to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits
            all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(all_probs, axis=0)

    def predict(self, texts) -> np.ndarray:
        return self.predict_proba(texts).argmax(axis=1)