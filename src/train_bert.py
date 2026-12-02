"""
train_bert.py — Fine-tune BERT for multi-label toxic-chat detection.

Trains on the leakage-free split from dataset.py (split by unique text), saves
a state_dict (portable, unlike pickling the whole model), and evaluates on the
held-out test split with per-label metrics.

Notes
-----
* Saves `state_dict`, not the whole model object. The original notebooks did
  `torch.save(model, ...)`, which pickles the class and breaks on load across
  transformers/torch versions (and is unsafe with weights_only).
* On CPU this is slow (hours per epoch on ~12k samples). Use a GPU (Colab /
  Kaggle) for real training. The TF-IDF baseline (baseline.py) is the fast
  reference point.

Run (GPU recommended):
    python src/dataset.py
    python src/train_bert.py --epochs 3 --batch 32
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm

from dataset import LABELS, build
from model import ToxicChatDataset, MODEL_NAME

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def _load(name: str) -> pd.DataFrame:
    if not (PROC / f"{name}.json").exists():
        build()
    return pd.read_json(PROC / f"{name}.json")


@torch.no_grad()
def evaluate(model, loader, device, threshold: float = 0.5):
    model.eval()
    preds, trues = [], []
    for batch in tqdm(loader, desc="eval", leave=False):
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        ).logits
        probs = torch.sigmoid(logits).cpu().numpy()
        preds.append((probs >= threshold).astype(int))
        trues.append(batch["labels"].numpy().astype(int))
    return np.vstack(preds), np.vstack(trues)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out", default=str(MODELS / "toxic_bert.pt"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cpu":
        print("[warning] No GPU detected — BERT training will be very slow. "
              "Consider src/baseline.py for a fast reference, or train on Colab/Kaggle.")

    train, val, test = _load("train"), _load("val"), _load("test")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

    train_dl = DataLoader(ToxicChatDataset(train, tokenizer), batch_size=args.batch, shuffle=True)
    val_dl = DataLoader(ToxicChatDataset(val, tokenizer), batch_size=args.batch)
    test_dl = DataLoader(ToxicChatDataset(test, tokenizer), batch_size=args.batch)

    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS), problem_type="multi_label_classification"
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in tqdm(train_dl, desc=f"epoch {epoch}"):
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            out.loss.backward()
            optimizer.step()
            total += out.loss.item()

        vp, vt = evaluate(model, val_dl, device)
        print(f"epoch {epoch}: train_loss={total/len(train_dl):.4f} "
              f"val_macro_f1={f1_score(vt, vp, average='macro', zero_division=0):.3f}")

    # Final held-out test evaluation
    tp, tt = evaluate(model, test_dl, device)
    print("\nTest set:\n" + classification_report(tt, tp, target_names=LABELS, zero_division=0, digits=3))
    macro = f1_score(tt, tp, average="macro", zero_division=0)
    micro = f1_score(tt, tp, average="micro", zero_division=0)
    print(f"Macro-F1 {macro:.3f} | Micro-F1 {micro:.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "labels": LABELS}, args.out)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "bert_metrics.json").write_text(json.dumps({
        "model": "bert-base-uncased", "test_size": int(len(test)),
        "macro_f1": round(float(macro), 3), "micro_f1": round(float(micro), 3),
        "per_label": {lab: round(float(f1_score(tt[:, i], tp[:, i], zero_division=0)), 3)
                      for i, lab in enumerate(LABELS)},
    }, indent=2))
    print(f"\nSaved model -> {args.out}")


if __name__ == "__main__":
    main()
