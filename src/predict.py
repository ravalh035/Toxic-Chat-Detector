"""
predict.py — Classify new messages with a trained BERT model.

Loads the state_dict saved by train_bert.py (not a pickled model object).

Run:
    python src/predict.py --text "I never said that, you always twist my words"
    python src/predict.py          # runs a few built-in examples
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import BertTokenizer, BertForSequenceClassification

from model import MODEL_NAME, MAX_LEN

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "toxic_bert.pt"

EXAMPLES = [
    "I never said that. You always twist my words.",
    "You're perfect, don't ever change, I can't live without you.",
    "Fine. Do whatever you want, I don't care anymore.",
    "Hey, what time are we meeting tomorrow?",
]


class ToxicClassifier:
    def __init__(self, model_path: Path = DEFAULT_MODEL, device: str | None = None):
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"No model at {model_path}. Train one with 'python src/train_bert.py' "
                f"(or point --model at a checkpoint)."
            )
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
        self.labels = ckpt["labels"]
        self.tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
        self.model = BertForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=len(self.labels),
            problem_type="multi_label_classification",
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, text: str, threshold: float = 0.5) -> dict:
        enc = self.tokenizer(text, max_length=MAX_LEN, padding="max_length",
                             truncation=True, return_tensors="pt").to(self.device)
        probs = torch.sigmoid(self.model(**enc).logits).squeeze(0).cpu().tolist()
        scored = {lab: round(p, 3) for lab, p in zip(self.labels, probs)}
        hits = [lab for lab, p in scored.items() if p >= threshold and lab != "neutral"]
        return {"labels": hits or ["neutral"], "scores": scored}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=None)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    clf = ToxicClassifier(Path(args.model))
    texts = [args.text] if args.text else EXAMPLES
    for t in texts:
        out = clf.predict(t, threshold=args.threshold)
        print(f"\nText: {t}\nPredicted: {out['labels']}")


if __name__ == "__main__":
    main()
