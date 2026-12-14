from __future__ import annotations

import re
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

LABELS = ["negative", "neutral", "positive"]


def rating_to_label(rating: float) -> str:
    """1-2 stars -> negative, 3 -> neutral, 4-5 -> positive."""
    if rating <= 2:
        return "negative"
    if rating == 3:
        return "neutral"
    return "positive"


_URL = re.compile(r"https?://\S+")
_SPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = _URL.sub(" ", str(text).lower())
    return _SPACE.sub(" ", text).strip()


class SentimentClassifier:
    """TF-IDF (words + bigrams) followed by logistic regression."""

    def __init__(self, max_features: int = 50_000):
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2),
                                      min_df=2, max_features=max_features, sublinear_tf=True)),
            # class_weight balances the small neutral class against the large positive/negative ones
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ])

    def fit(self, texts, labels) -> "SentimentClassifier":
        self.pipeline.fit(list(texts), list(labels))
        return self

    def predict(self, texts) -> list[str]:
        return list(self.pipeline.predict(list(texts)))

    def predict_one(self, text: str) -> str:
        return self.predict([text])[0]

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path) -> "SentimentClassifier":
        obj = cls.__new__(cls)
        obj.pipeline = joblib.load(path)
        return obj
