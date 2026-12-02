"""
model.py — Dataset wrapper and label constants shared by the BERT scripts.
"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset

from dataset import LABELS  # single source of truth for the label order

MODEL_NAME = "bert-base-uncased"
MAX_LEN = 64


class ToxicChatDataset(Dataset):
    def __init__(self, df, tokenizer, max_len: int = MAX_LEN):
        self.texts = df["text"].astype(str).tolist()
        self.labels = df[LABELS].values.astype("float32")
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx]),
        }
