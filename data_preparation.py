"""
Builds the binary profanity classification dataset: loads the raw dataset,
extracts a profanity word list for the rule-based baseline, augments with
synthetic templates, and saves both to data/.
"""

import os
import random
import re
import pandas as pd
from preprocessing import STOP_WORDS

PROFANE_TEMPLATES = [
    "He said {} to her.",
    "She shouted {} at the crowd.",
    "Don't ever say {} again.",
    "I can't believe you said {}.",
    "He called her a {}.",
    "That {} really hurt my feelings.",
    "They kept yelling {} at him.",
    "The comment contained the word {}.",
    "Using the word {} is inappropriate.",
    "She was shocked to hear {}.",
]

NEUTRAL_WORDS = [
    "apple", "book", "chair", "table", "window", "door", "flower", "river",
    "mountain", "cloud", "school", "friend", "family", "music", "garden",
    "sun", "moon", "star", "ocean", "forest", "bird", "light", "smile",
    "dream", "hope", "peace", "kindness", "wisdom", "courage", "joy",
    "laptop", "pencil", "notebook", "coffee", "library", "teacher", "student",
    "airplane", "bicycle", "camera", "guitar", "painting", "movie", "bread",
    "water", "tree", "road", "bridge", "city", "village", "market", "hospital",
    "park", "beach", "island", "desert", "cave", "hill", "valley", "field",
]

NEUTRAL_TEMPLATES = [
    "She placed the {} on the table.",
    "He bought a new {} yesterday.",
    "The {} was very beautiful.",
    "I love looking at the {}.",
    "We saw a {} near the river.",
    "The {} made everyone happy.",
    "She gave him a lovely {}.",
    "There was a {} in the garden.",
    "He found a {} on the ground.",
    "The {} reminded her of home.",
]


def load_dataset(filepath: str) -> pd.DataFrame:
    """Load the raw dataset (expected columns: is_offensive, text)."""
    df = pd.read_csv(filepath)
    print(f"Loaded {df.shape[0]} rows, columns: {df.columns.tolist()}")
    print(df["is_offensive"].value_counts())

    df = df.rename(columns={"is_offensive": "label"})
    return df[["text", "label"]].dropna()


def extract_offensive_words(df: pd.DataFrame, top_n: int = 200) -> list:
    """Find words that occur disproportionately in offensive text, so common
    English words aren't flagged by the rule-based model."""

    def word_counts(texts):
        counts = {}
        for text in texts:
            for token in re.findall(r"\b[a-z]{2,}\b", text.lower()):
                counts[token] = counts.get(token, 0) + 1
        return counts

    off_freq = word_counts(df[df["label"] == 1]["text"].astype(str))
    safe_freq = word_counts(df[df["label"] == 0]["text"].astype(str))

    candidates = []
    for word, off_count in off_freq.items():
        if word in STOP_WORDS or off_count <= 3:
            continue
        ratio = off_count / (safe_freq.get(word, 0) + 1)
        if ratio > 3.0:
            candidates.append((word, ratio, off_count))

    candidates.sort(key=lambda x: (x[1], x[2]), reverse=True)
    result = [w[0] for w in candidates[:top_n]]
    print(f"Extracted {len(result)} offensive words. Top 10: {result[:10]}")
    return result


def augment_dataset(df: pd.DataFrame, offensive_words: list) -> pd.DataFrame:
    """Add synthetic template sentences on top of the original labeled data
    to broaden sentence-structure coverage."""
    records = [{"text": t, "label": 1} for t in df[df["label"] == 1]["text"].astype(str)]
    for word in random.sample(offensive_words, min(100, len(offensive_words))):
        for template in random.sample(PROFANE_TEMPLATES, k=2):
            records.append({"text": template.format(word), "label": 1})

    records += [{"text": t, "label": 0} for t in df[df["label"] == 0]["text"].astype(str)]
    for word in random.sample(NEUTRAL_WORDS, min(100, len(NEUTRAL_WORDS))):
        for template in random.sample(NEUTRAL_TEMPLATES, k=2):
            records.append({"text": template.format(word), "label": 0})

    augmented_df = pd.DataFrame(records).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Augmented dataset size: {len(augmented_df)}")
    print(augmented_df["label"].value_counts())
    return augmented_df


def main():
    csv_path = "data/English_profanity_words.csv"
    if not os.path.exists(csv_path):
        print(f"Dataset not found at '{csv_path}'.")
        print("Download from: https://www.kaggle.com/datasets/muhammadatef/english-profanity-words-dataset")
        return

    df = load_dataset(csv_path)
    offensive_words = extract_offensive_words(df, top_n=300)
    augmented_df = augment_dataset(df, offensive_words)

    os.makedirs("data", exist_ok=True)
    augmented_df.to_csv("data/dataset_binary.csv", index=False)
    with open("data/offensive_words.txt", "w") as f:
        f.write("\n".join(offensive_words))

    print("Saved data/dataset_binary.csv and data/offensive_words.txt")
    return augmented_df, offensive_words


if __name__ == "__main__":
    main()