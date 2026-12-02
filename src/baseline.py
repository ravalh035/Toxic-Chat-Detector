"""
baseline.py — Fast, leakage-free TF-IDF + Logistic Regression baseline.

Trains in a few seconds on CPU and reports honest per-label metrics on the
held-out test split produced by dataset.py (split by unique text, so no
sentence leaks between train and test).

This baseline exists so the project has a reproducible, non-leaked reference
point. The BERT model (train_bert.py) should beat it to justify its cost;
if it only matches this, the transformer is not earning its keep.

Run:
    python src/dataset.py       # build the clean split first
    python src/baseline.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import classification_report, f1_score

from dataset import LABELS, build

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
RESULTS = Path(__file__).resolve().parents[1] / "results"


def _load(name: str) -> pd.DataFrame:
    path = PROC / f"{name}.json"
    if not path.exists():
        build()
    return pd.read_json(PROC / f"{name}.json")


def main():
    train, test = _load("train"), _load("test")

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40000, sublinear_tf=True)
    X_tr = vec.fit_transform(train["text"])
    X_te = vec.transform(test["text"])
    Y_tr = train[LABELS].values
    Y_te = test[LABELS].values

    clf = OneVsRestClassifier(LogisticRegression(max_iter=2000, class_weight="balanced"))
    clf.fit(X_tr, Y_tr)
    pred = clf.predict(X_te)

    report = classification_report(Y_te, pred, target_names=LABELS, zero_division=0, digits=3)
    print(report)
    macro = f1_score(Y_te, pred, average="macro", zero_division=0)
    micro = f1_score(Y_te, pred, average="micro", zero_division=0)
    print(f"Macro-F1 {macro:.3f} | Micro-F1 {micro:.3f} | test size {len(test):,}")

    RESULTS.mkdir(exist_ok=True)
    metrics = {
        "model": "tfidf+logreg", "test_size": int(len(test)),
        "macro_f1": round(float(macro), 3), "micro_f1": round(float(micro), 3),
        "per_label": {
            lab: round(float(f1_score(Y_te[:, i], pred[:, i], zero_division=0)), 3)
            for i, lab in enumerate(LABELS)
        },
    }
    (RESULTS / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved: {RESULTS/'baseline_metrics.json'}")


if __name__ == "__main__":
    main()
