"""Load the DoorDash / Grubhub / Uber Eats app review dataset and label sentiment from star ratings."""
from __future__ import annotations

import pandas as pd

from .classifier import rating_to_label

DEFAULT_PATH = "data/Final data.csv"


def load_reviews(path: str = DEFAULT_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["content", "score", "Apps"])
    df = df.rename(columns={"content": "text", "score": "rating", "Apps": "app"})
    df = df.dropna(subset=["text"])
    df = df[df["rating"].between(1, 5)]                # one row has an invalid 0 rating
    df = df[df["text"].str.strip().str.len() > 0]
    df = df.drop_duplicates(subset=["text", "rating"])  # many identical short reviews ("good", "great")
    df["label"] = df["rating"].apply(rating_to_label)
    return df.reset_index(drop=True)
