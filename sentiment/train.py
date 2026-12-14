"""Train and evaluate the sentiment classifier.

    python -m sentiment.train --data "data/Final data.csv"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from .classifier import LABELS, SentimentClassifier
from .data import DEFAULT_PATH, load_reviews


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=DEFAULT_PATH)
    p.add_argument("--sample", type=int, default=600_000,
                   help="rows to use (stratified); 0 = all")
    p.add_argument("--model-out", default="models/sentiment.joblib")
    p.add_argument("--reports", default="reports")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    df = load_reviews(args.data)
    print(f"Loaded {len(df):,} unique reviews")
    if args.sample and args.sample < len(df):
        df, _ = train_test_split(df, train_size=args.sample, stratify=df["label"], random_state=args.seed)

    train, test = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=args.seed)
    clf = SentimentClassifier().fit(train["text"], train["label"])
    pred = clf.predict(test["text"])

    acc = accuracy_score(test["label"], pred)
    macro_f1 = f1_score(test["label"], pred, average="macro")
    report = classification_report(test["label"], pred, labels=LABELS, digits=3)
    per_app = {
        app: round(accuracy_score(g["label"], [pred[i] for i in range(len(test)) if mask[i]]), 3)
        for app, g in test.groupby("app")
        for mask in [(test["app"] == app).to_numpy()]
    }
    print(report)

    out = Path(args.reports)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({
        "train_rows": len(train), "test_rows": len(test),
        "accuracy": round(acc, 4), "macro_f1": round(macro_f1, 4),
        "label_counts": df["label"].value_counts().to_dict(),
        "accuracy_by_app": per_app,
    }, indent=2))
    (out / "classification_report.txt").write_text(report)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(test["label"], pred, labels=LABELS,
                                            normalize="true", values_format=".2f",
                                            cmap="Blues", ax=ax, colorbar=False)
    ax.set_title("Confusion matrix (row-normalized)")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)

    clf.save(args.model_out)
    print(f"accuracy={acc:.3f} macro_f1={macro_f1:.3f}; model saved to {args.model_out}")


if __name__ == "__main__":
    main()
