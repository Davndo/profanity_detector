"""Text preprocessing: cleaning, tokenization, stopword removal, lemmatization."""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

STOP_WORDS = set(stopwords.words("english"))
NEGATIONS = {"no", "not", "nor", "never", "none", "neither"}
lemmatizer = WordNetLemmatizer()


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list:
    return word_tokenize(text)


def remove_stopwords(tokens: list) -> list:
    return [t for t in tokens if t not in STOP_WORDS or t in NEGATIONS]


def lemmatize(tokens: list) -> list:
    return [lemmatizer.lemmatize(t) for t in tokens]


def preprocess(text: str, join: bool = True, normalizer=None):
    """Run the full pipeline. If `normalizer` is given (e.g. a
    RuleBasedClassifier.canonicalize bound method), it runs first so masked
    or leetspeak profanity is normalized before features are extracted.
    Returns a string if join=True, else a token list."""
    if normalizer is not None:
        text = normalizer(text)
    tokens = tokenize(clean_text(text))
    tokens = remove_stopwords(tokens)
    tokens = lemmatize(tokens)
    tokens = [t for t in tokens if len(t) > 1]
    return " ".join(tokens) if join else tokens


if __name__ == "__main__":
    samples = [
        "He said F**K to her!!!",
        "She placed the beautiful flower on the table.",
        "Don't ever say sh1t again, please.",
        "The mountain view was absolutely breathtaking.",
    ]
    for s in samples:
        print(f"Original : {s}")
        print(f"Processed: {preprocess(s)}")
        print()