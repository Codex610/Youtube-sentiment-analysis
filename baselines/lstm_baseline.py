"""
lstm_baseline.py
----------------
LSTM baseline for 3-class sentiment classification.

Architecture:
    Embedding(30000, 128) → LSTM(128, 1-layer) → Linear(128, 3)

Can be imported (run_lstm()) or run standalone:
    python baselines/lstm_baseline.py
"""

import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, classification_report
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import ID2LABEL
from src.utils import set_seed


# ──────────────────────────────────────────────────────────────
# Simple word-level tokenizer
# ──────────────────────────────────────────────────────────────

class WordTokenizer:
    """
    Minimal word-level tokenizer built from a training corpus.

    Special tokens
    --------------
    <PAD>  index 0 — padding
    <UNK>  index 1 — unknown words
    """

    PAD_IDX = 0
    UNK_IDX = 1

    def __init__(self, vocab_size: int = 30_000) -> None:
        self.vocab_size = vocab_size
        self.word2idx: dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word: dict[int, str] = {0: "<PAD>", 1: "<UNK>"}

    def build_vocab(self, texts: list[str]) -> None:
        """Build vocabulary from a list of raw text strings."""
        counter: Counter = Counter()
        for text in texts:
            tokens = text.lower().split()
            counter.update(tokens)

        # Take the most common (vocab_size - 2) words (reserve 0, 1 for special)
        for word, _count in counter.most_common(self.vocab_size - 2):
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word

    def encode(self, text: str, max_length: int = 128) -> list[int]:
        """Convert text to a list of integer token IDs (truncated/padded)."""
        tokens = text.lower().split()[:max_length]
        ids = [self.word2idx.get(tok, self.UNK_IDX) for tok in tokens]
        # Pad to max_length
        ids += [self.PAD_IDX] * (max_length - len(ids))
        return ids


# ──────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────

class LSTMDataset(Dataset):
    """PyTorch Dataset for LSTM training."""

    def __init__(self, df: pd.DataFrame, tokenizer: WordTokenizer, max_length: int = 128):
        self.texts = df["comment_text"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        ids = self.tokenizer.encode(self.texts[idx], self.max_length)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ──────────────────────────────────────────────────────────────
# LSTM model
# ──────────────────────────────────────────────────────────────

class LSTMClassifier(nn.Module):
    """
    Single-layer bidirectional LSTM classifier.

    Architecture
    ------------
    Embedding(vocab_size, embed_dim)
    → LSTM(embed_dim, hidden_size, num_layers=1, batch_first=True)
    → take the last hidden state
    → Dropout(0.3)
    → Linear(hidden_size, num_classes)
    """

    def __init__(
        self,
        vocab_size: int = 30_000,
        embed_dim: int = 128,
        hidden_size: int = 128,
        num_classes: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=0,
        )
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        input_ids : LongTensor  [batch, seq_len]

        Returns
        -------
        logits : FloatTensor  [batch, num_classes]
        """
        # [batch, seq_len, embed_dim]
        embedded = self.embedding(input_ids)

        # output: [batch, seq_len, hidden_size]
        # h_n:    [1, batch, hidden_size]
        output, (h_n, _c_n) = self.lstm(embedded)

        # Take the final hidden state
        last_hidden = h_n.squeeze(0)  # [batch, hidden_size]

        out = self.dropout(last_hidden)
        logits = self.fc(out)         # [batch, num_classes]
        return logits


# ──────────────────────────────────────────────────────────────
# Train / eval helpers
# ──────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        ids = batch["input_ids"].to(device)
        labels = batch["label"].to(device)
        optimizer.zero_grad()
        logits = model(ids)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def eval_epoch(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            labels = batch["label"].tolist()
            logits = model(ids)
            preds = torch.argmax(logits, dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels)
    return all_preds, all_labels


# ──────────────────────────────────────────────────────────────
# Main function (importable + CLI)
# ──────────────────────────────────────────────────────────────

def run_lstm(
    train_path: str = "data/processed/train.csv",
    test_path: str = "data/processed/test.csv",
    results_path: str = "results/baseline_comparison.csv",
    vocab_size: int = 30_000,
    embed_dim: int = 128,
    hidden_size: int = 128,
    num_epochs: int = 5,
    batch_size: int = 64,
    lr: float = 1e-3,
    max_length: int = 128,
    seed: int = 42,
) -> float:
    """
    Train LSTM baseline and return macro-F1 on the test set.

    Returns
    -------
    float  macro-F1 on the test set
    """
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"LSTM baseline | device={device}")

    # ── Load data ──────────────────────────────────────────────
    print("Loading data…")
    train_df = pd.read_csv(train_path).dropna(subset=["comment_text", "label"])
    test_df = pd.read_csv(test_path).dropna(subset=["comment_text", "label"])

    # ── Build vocabulary from training data ────────────────────
    print(f"Building vocabulary (vocab_size={vocab_size})…")
    tokenizer = WordTokenizer(vocab_size=vocab_size)
    tokenizer.build_vocab(train_df["comment_text"].astype(str).tolist())

    # ── Datasets and DataLoaders ───────────────────────────────
    train_ds = LSTMDataset(train_df, tokenizer, max_length)
    test_ds = LSTMDataset(test_df, tokenizer, max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # ── Model, optimiser, loss ─────────────────────────────────
    model = LSTMClassifier(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_size=hidden_size,
        num_classes=3,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # ── Training loop ──────────────────────────────────────────
    for epoch in range(1, num_epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        preds, labels = eval_epoch(model, test_loader, device)
        test_f1 = f1_score(labels, preds, average="macro", zero_division=0)
        print(f"  Epoch {epoch}/{num_epochs} | train_loss={train_loss:.4f} | test_macro_f1={test_f1:.4f}")

    # ── Final evaluation ───────────────────────────────────────
    preds, labels = eval_epoch(model, test_loader, device)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    class_names = [ID2LABEL[i] for i in sorted(ID2LABEL.keys())]
    report = classification_report(labels, preds, target_names=class_names, zero_division=0)

    print("\n=== LSTM Baseline ===")
    print(report)
    print(f"Macro-F1: {macro_f1:.4f}")

    # ── Append to results CSV ──────────────────────────────────
    Path(results_path).parent.mkdir(parents=True, exist_ok=True)
    file_exists = Path(results_path).exists()
    with open(results_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Model", "Macro-F1", "Notes"])
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "Model": "LSTM",
            "Macro-F1": f"{macro_f1:.4f}",
            "Notes": f"embed={embed_dim}, hidden={hidden_size}, epochs={num_epochs}",
        })

    return macro_f1


# ──────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LSTM baseline")
    parser.add_argument("--train", default="data/processed/train.csv")
    parser.add_argument("--test", default="data/processed/test.csv")
    parser.add_argument("--results", default="results/baseline_comparison.csv")
    args = parser.parse_args()

    score = run_lstm(
        train_path=args.train,
        test_path=args.test,
        results_path=args.results,
    )
    print(f"\nFinal macro-F1: {score:.4f}")
