"""
Smoke tests for the toxic-chat data pipeline.

Run:
    pytest -q
"""
import os
import sys

import pandas as pd
import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from dataset import LABELS, TOXIC_LABELS, _norm, dedupe, split


def test_label_set():
    assert len(LABELS) == 8
    assert "neutral" in LABELS
    assert "neutral" not in TOXIC_LABELS


def test_normalisation_collapses_variants():
    assert _norm("I never SAID that!!!") == _norm("i never said that")
    assert _norm("  Hello,   world  ") == "hello world"


def test_dedupe_unions_labels_and_marks_neutral():
    raw = pd.DataFrame([
        {"text": "You always twist my words", "labels": ["gaslighting"]},
        {"text": "you always twist my words!!", "labels": ["blame_shifting"]},  # dup -> union
        {"text": "What time is dinner?", "labels": []},                          # -> neutral
    ])
    out = dedupe(raw)
    assert len(out) == 2
    row = out[out["text"].str.contains("twist")].iloc[0]
    assert row["gaslighting"] == 1 and row["blame_shifting"] == 1
    neutral_row = out[out["text"].str.contains("dinner")].iloc[0]
    assert neutral_row["neutral"] == 1


def test_split_has_no_text_leakage():
    df = dedupe(pd.DataFrame([{"text": f"message number {i}", "labels": []} for i in range(100)]))
    tr, va, te = split(df, seed=0)
    texts_tr, texts_va, texts_te = set(tr["text"]), set(va["text"]), set(te["text"])
    assert texts_tr.isdisjoint(texts_va)
    assert texts_tr.isdisjoint(texts_te)
    assert texts_va.isdisjoint(texts_te)
    assert len(tr) + len(va) + len(te) == len(df)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
