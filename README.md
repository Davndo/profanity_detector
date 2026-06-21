# English Profanity Detection System
COMP6885001 — Natural Language Processing, Semester 4 2025/2026
Group 17 · BINUS University

Detects profanity in English text (including masked/leetspeak forms like
f**k, sh1t) using a regex baseline, three classical ML models, and a
fine-tuned DistilBERT model, with a Streamlit web interface for testing.

## Live demo
[Click Here To Try](https://huggingface.co/spaces/Louviette/profanity-detection)

## Requirements
- Python 3.10+
- pip

## Quick start
Pretrained models are already included in this repo under `models/`, so
you can run the app directly without retraining anything:

```
pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens at http://localhost:8501.

## App features
- **Single Text** — classify one sentence with all loaded models, with
  profanity highlighting.
- **Batch Analysis** — classify multiple lines at once, with summary
  metrics, a distribution chart, and CSV export.
- **Model Comparison** — accuracy/precision/recall/F1 across all models.

## Retraining from scratch (optional)
Only needed if you want to reproduce or modify the training pipeline.
Run in this exact order — each step uses the previous step's output:

```
python data_preparation.py      # builds data/dataset_binary.csv + offensive_words.txt
python train_models.py          # trains Naive Bayes, SVM, Logistic Regression
python train_transformer.py     # fine-tunes DistilBERT (slowest step: ~60-90 min on CPU)
python -m streamlit run app.py  # launches the app at http://localhost:8501
```

`train_transformer.py` is by far the slowest step (downloads ~270MB of
pretrained weights, then fine-tunes for 3 epochs). Let it run uninterrupted;
do not let the machine sleep. If torch/transformers aren't installed or this
step is skipped, the app still works with the 3 classical models.

To run `data_preparation.py`, first place the raw dataset at
`data/english_profanity_words.csv` with columns `is_offensive` and `text`
(Kaggle: english-profanity-words-dataset).

> **Note:** the synthetic template augmentation in `data_preparation.py`
> isn't seeded, so re-running it from scratch produces a slightly different
> augmented dataset each time (the train/val/test split and model training
> themselves are seeded, but the augmentation step isn't) — exact metrics
> may differ slightly from those reported in the paper.

## Re-running after changes
If you edit `preprocessing.py` or `rule_based.py`, re-run `train_models.py`
and `train_transformer.py` afterward — saved models assume the preprocessing
used at training time matches inference time.

## File overview
| File | Purpose |
|---|---|
| `data_preparation.py` | Builds the training dataset and profanity word list |
| `preprocessing.py` | Text cleaning, tokenization, stopword removal, lemmatization |
| `rule_based.py` | Regex profanity matcher (drives highlighting + masked-word normalization) |
| `train_models.py` | Trains the 3 classical ML models |
| `train_transformer.py` | Fine-tunes DistilBERT |
| `model_utils.py` | Shared decision-threshold tuning used by all models |
| `transformer_model.py` | Wraps the fine-tuned DistilBERT for inference |
| `ablation.py` | Measures canonicalization's effect on masked-profanity recall (paper Table III) |
| `latency.py` | Measures per-model inference latency (paper Table IV) |
| `app.py` | Streamlit web app |
