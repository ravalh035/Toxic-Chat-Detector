"""
dataset.py — Build one clean, de-duplicated multi-label dataset from the raw files.

Why this exists
---------------
The raw dumps in data/raw/ overlap heavily and contain large numbers of
repeated sentences (some files hold only ~100-200 unique texts repeated tens of
thousands of times). If you split those rows randomly, the *same sentence*
lands in both train and test, so a model can score ~100% F1 by memorising
templates while learning nothing that generalises.

This module fixes that by:
  1. Merging every raw source into one table of (text, labels).
  2. Collapsing duplicate texts, unioning their labels.
  3. Splitting by UNIQUE TEXT, so no sentence appears in more than one split.

Label set (multi-label; a message can have several):
  blame_shifting, control_behavior, emotional_withholding, gaslighting,
  guilt_tripping, love_bombing, passive_aggression, neutral
`neutral` means "no toxic label".
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = [
    "blame_shifting", "control_behavior", "emotional_withholding",
    "gaslighting", "guilt_tripping", "love_bombing",
    "passive_aggression", "neutral",
]
TOXIC_LABELS = [l for l in LABELS if l != "neutral"]

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


def _norm(text: str) -> str:
    """Normalise for duplicate detection (case/punctuation/whitespace-insensitive)."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", str(text).lower())).strip()


def _iter_flat(records) -> list[dict]:
    """A flat file is a list of {text, labels}."""
    rows = []
    for r in records:
        if isinstance(r, dict) and "text" in r:
            rows.append({"text": r["text"], "labels": list(r.get("labels") or [])})
    return rows


def _iter_chats(records) -> list[dict]:
    """A chat file is a list of {chat_id, messages:[{text, toxicity_labels}]}."""
    rows = []
    for chat in records:
        for m in chat.get("messages", []):
            if "text" in m:
                rows.append({"text": m["text"], "labels": list(m.get("toxicity_labels") or [])})
    return rows


def load_raw() -> pd.DataFrame:
    rows: list[dict] = []
    for path in sorted(RAW_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:  # skip unreadable files rather than fail the whole build
            print(f"  [skip] {path.name}: {e}")
            continue
        if not isinstance(data, list) or not data:
            continue
        first = data[0]
        if isinstance(first, dict) and "messages" in first:
            new = _iter_chats(data)
        else:
            new = _iter_flat(data)
        print(f"  {path.name}: {len(new)} rows")
        rows.extend(new)
    return pd.DataFrame(rows)


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse duplicate texts, unioning their labels; keep only known labels."""
    df = df[df["text"].astype(str).str.strip() != ""].copy()
    df["key"] = df["text"].map(_norm)
    df = df[df["key"] != ""]

    merged = {}
    for _, r in df.iterrows():
        k = r["key"]
        labs = {l for l in r["labels"] if l in TOXIC_LABELS}
        if k not in merged:
            merged[k] = {"text": r["text"], "labels": set()}
        merged[k]["labels"] |= labs

    out = pd.DataFrame([
        {"text": v["text"], "labels": sorted(v["labels"]) or ["neutral"]}
        for v in merged.values()
    ])
    # One-hot encode
    for lab in LABELS:
        out[lab] = out["labels"].apply(lambda xs: int(lab in xs))
    return out.reset_index(drop=True)


def split(df: pd.DataFrame, seed: int = 42, val=0.15, test=0.15):
    """Split by unique text (already deduped), so no leakage between splits."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n_test = int(len(df) * test)
    n_val = int(len(df) * val)
    test_i = idx[:n_test]
    val_i = idx[n_test:n_test + n_val]
    train_i = idx[n_test + n_val:]
    return (df.iloc[train_i].reset_index(drop=True),
            df.iloc[val_i].reset_index(drop=True),
            df.iloc[test_i].reset_index(drop=True))


def build(save: bool = True) -> pd.DataFrame:
    print("Loading raw files...")
    raw = load_raw()
    print(f"Total raw rows: {len(raw):,}")
    clean = dedupe(raw)
    print(f"Unique texts after de-duplication: {len(clean):,}")
    print("Label counts:\n" + clean[LABELS].sum().to_string())

    if save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        tr, va, te = split(clean)
        clean.to_json(OUT_DIR / "clean_dataset.json", orient="records", force_ascii=False, indent=2)
        for name, part in [("train", tr), ("val", va), ("test", te)]:
            part.to_json(OUT_DIR / f"{name}.json", orient="records", force_ascii=False)
        print(f"\nSaved: {OUT_DIR/'clean_dataset.json'} and train/val/test.json")
        print(f"Split sizes: train {len(tr):,} | val {len(va):,} | test {len(te):,}")
    return clean


if __name__ == "__main__":
    build()
