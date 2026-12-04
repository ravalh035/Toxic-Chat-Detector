# Toxic-Chat Detector — Multi-Label Detection of Toxic Relationship Patterns

A multi-label NLP classifier that tags short chat messages with the toxic
communication patterns they contain. A single message can carry more than one
label (or none).

**Labels:** `blame_shifting`, `control_behavior`, `emotional_withholding`,
`gaslighting`, `guilt_tripping`, `love_bombing`, `passive_aggression`,
`neutral` (no toxic label).

Two models are provided:

- **TF-IDF + Logistic Regression** (`src/baseline.py`) — trains in seconds on
  CPU, a reproducible reference.
- **Fine-tuned BERT** (`src/train_bert.py`) — `bert-base-uncased` for
  multi-label classification.

> Built as a personal NLP project. It is a research prototype for studying
> communication patterns — **not** a diagnostic tool and not a substitute for
> professional judgement.

---

## The data problem this project takes seriously

The raw dumps in `data/raw/` total ~298k rows, but they are heavily templated:
after removing duplicates there are only **17,715 unique messages**, and most
are `neutral`. Earlier versions of this project split the raw rows randomly and
reported ~100% F1 — but because the *same sentence* appeared in both train and
test, that number measured memorisation, not detection.

`src/dataset.py` fixes this:

1. merges every raw source (flat files and structured chat logs),
2. collapses duplicate texts and unions their labels,
3. **splits by unique text**, so no message can appear in two splits.

All reported metrics use this leakage-free split.

Unique-message label counts after de-duplication:

| label | count |
|---|---|
| neutral | 13,630 |
| gaslighting | 695 |
| love_bombing | 634 |
| guilt_tripping | 624 |
| control_behavior | 621 |
| blame_shifting | 593 |
| passive_aggression | 576 |
| emotional_withholding | 352 |

---

## Results (leakage-free test split, 2,657 messages)

**TF-IDF + Logistic Regression baseline** — regenerate with `python src/baseline.py`
(`results/baseline_metrics.json`):

| Metric | Score |
|---|---|
| Macro-F1 | **0.947** |
| Micro-F1 | **0.983** |

Per-label F1: gaslighting 0.995 · guilt_tripping 0.995 · love_bombing 0.994 ·
neutral 0.994 · control_behavior 0.990 · blame_shifting 0.984 ·
passive_aggression 0.933 · **emotional_withholding 0.692** (hardest class — it
has the fewest unique examples and overlaps with passive aggression).

The BERT model (`results/bert_metrics.json`, produced by `src/train_bert.py`)
should beat this baseline to justify its cost. Because the data is still
largely template-generated, treat even these numbers as an upper bound on
real-world chat; the honest next step is evaluation on genuinely held-out,
human-written messages.

---

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate         # Windows   (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt

# 1. Build the clean, de-duplicated, leakage-free split
python src/dataset.py

# 2. Fast baseline (seconds on CPU)
python src/baseline.py

# 3. Fine-tune BERT (GPU strongly recommended — hours per epoch on CPU)
python src/train_bert.py --epochs 3 --batch 32

# 4. Predict on new text (after training a BERT model)
python src/predict.py --text "I never said that, you always twist my words"
```

### One-click GPU setup (Windows + NVIDIA)

On a machine with an NVIDIA GPU, `setup_gpu.ps1` creates a venv, installs the
CUDA build of PyTorch, verifies the GPU, builds the dataset, and (optionally)
trains BERT — in one command:

```powershell
.\setup_gpu.ps1 -Train            # setup + train on the GPU (batch 16)
# .\setup_gpu.ps1                  # setup only
# .\setup_gpu.ps1 -Train -Batch 8  # smaller batch if VRAM is tight
```

---

## Project layout

```
Toxic-Chat-Detector/
├── src/
│   ├── dataset.py        # merge + de-duplicate + leakage-free split
│   ├── baseline.py       # TF-IDF + Logistic Regression
│   ├── model.py          # dataset wrapper + label constants
│   ├── train_bert.py     # fine-tune BERT, save state_dict, evaluate
│   └── predict.py        # load a trained model and classify messages
├── data/
│   ├── raw/              # original JSON dumps
│   └── processed/        # clean_dataset.json + train/val/test.json (generated)
├── results/              # metrics JSON (generated)
├── notebooks/            # original experiment notebook (kept for reference)
├── tests/                # pytest
└── requirements.txt
```

## Notes on the modelling choices

- **Saves `state_dict`, not the whole model.** The original notebooks used
  `torch.save(model, ...)`, which pickles the class and fails to load across
  transformers/torch versions. `train_bert.py` saves weights plus the label
  order, and `predict.py` reloads them cleanly.
- **Trained weights are git-ignored.** The BERT checkpoints are hundreds of MB,
  over GitHub's file limit, so they are not committed — train locally or host
  them separately.

## Tests

```bash
pytest -q
```

## License

MIT — see [LICENSE](LICENSE).
