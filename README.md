# English Profanity Detection System
Natural Language Processing, BINUS University

Detects profanity in English text (including masked/leetspeak forms like
f**k, sh1t) using a regex baseline, three classical ML models, and a
fine-tuned DistilBERT model, with a Streamlit web interface for testing.

## Requirements
- Python 3.10+
- pip

## Setup
```
pip install -r requirements.txt
```

## Data
Place the raw dataset at `data/English_profanity_words.csv` with columns
`is_offensive` and `text` (Kaggle: english-profanity-words-dataset).

## Running the pipeline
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

## App features
- **Single Text** — classify one sentence with all loaded models, with
  profanity highlighting.
- **Batch Analysis** — classify multiple lines at once, with summary
  metrics, a distribution chart, and CSV export.
- **Model Comparison** — accuracy/precision/recall/F1 across all models.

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
| `app.py` | Streamlit web app |

## Re-running after changes
If you edit `preprocessing.py` or `rule_based.py`, re-run `train_models.py`
and `train_transformer.py` afterward — saved models assume the preprocessing
used at training time matches inference time.
