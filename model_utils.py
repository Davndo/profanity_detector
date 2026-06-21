"""
Shared helpers for probability-threshold-tuned predictions.

Models trained with class_weight="balanced" (needed here because the
dataset is ~80/20 safe/offensive) do not have a well-calibrated 0.5 cutoff
on predict_proba: leaf/vote-weighted probabilities skew toward the
minority class even on ambiguous or feature-sparse input. Rather than
removing class balancing (which tanks recall on real offensive text),
we tune the decision threshold on a held-out validation split.
"""

import numpy as np
from sklearn.metrics import f1_score

DEFAULT_THRESHOLD = 0.5


def best_threshold(y_true, proba, grid=None) -> float:
    """Return the probability cutoff that maximizes F1 on validation data."""
    if grid is None:
        grid = np.arange(0.30, 0.71, 0.02)
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def predict_with_threshold(model, X, threshold: float = DEFAULT_THRESHOLD):
    """Predict labels with a tuned cutoff instead of the model's default
    0.5. Returns (predictions, confidence_for_predicted_class)."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
        pred = (proba >= threshold).astype(int)
        conf = np.where(pred == 1, proba, 1 - proba)
        return pred, conf
    pred = model.predict(X)
    return pred, None