"""
dataset.py
----------
PyTorch Dataset and DataLoader wrappers for YouTube comment data.

Classes
-------
YouTubeCommentDataset  — torch.utils.data.Dataset reading from CSV
get_dataloader         — convenience factory that returns a DataLoader
"""

import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import DistilBertTokenizerFast

# Make sure project root is importable when called directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ──────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────

class YouTubeCommentDataset(Dataset):
    """
    Dataset that tokenises YouTube comments on the fly.

    Parameters
    ----------
    csv_path : str
        Path to a CSV file with at least ``comment_text`` and ``label``
        columns.
    tokenizer : DistilBertTokenizerFast
        Pre-loaded HuggingFace tokenizer.
    max_length : int
        Maximum number of tokens (default 128).
    """

    # Label vocabulary (shared with model.py)
    LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
    ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}

    def __init__(
        self,
        csv_path: str,
        tokenizer: DistilBertTokenizerFast,
        max_length: int = 128,
    ) -> None:
        super().__init__()
        self.max_length = max_length
        self.tokenizer = tokenizer

        # Load and validate the CSV
        df = pd.read_csv(csv_path, dtype={"label": int})
        if "comment_text" not in df.columns or "label" not in df.columns:
            raise ValueError(
                f"CSV at {csv_path} must have 'comment_text' and 'label' columns."
            )

        # Drop rows with missing text or labels
        df.dropna(subset=["comment_text", "label"], inplace=True)
        df["comment_text"] = df["comment_text"].astype(str)
        df["label"] = df["label"].astype(int)

        self.texts: list[str] = df["comment_text"].tolist()
        self.labels: list[int] = df["label"].tolist()

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """
        Tokenise comment at index ``idx`` and return a dict of tensors.

        Returns
        -------
        dict with keys:
            input_ids      : LongTensor  [max_length]
            attention_mask : LongTensor  [max_length]
            label          : LongTensor  scalar
        """
        text = self.texts[idx]
        label = self.labels[idx]

        # Dynamic padding to max_length with truncation
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",   # pad to max_length so tensors stack in batches
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",    # return PyTorch tensors
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),          # [max_length]
            "attention_mask": encoding["attention_mask"].squeeze(0), # [max_length]
            "label": torch.tensor(label, dtype=torch.long),          # scalar
        }


# ──────────────────────────────────────────────────────────────
# DataLoader factory
# ──────────────────────────────────────────────────────────────

def get_dataloader(
    csv_path: str,
    tokenizer: DistilBertTokenizerFast,
    batch_size: int = 32,
    max_length: int = 128,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """
    Convenience function that builds a YouTubeCommentDataset and wraps
    it in a DataLoader.

    Parameters
    ----------
    csv_path : str
        Path to the split CSV (train / val / test).
    tokenizer : DistilBertTokenizerFast
        Pre-loaded HuggingFace tokenizer.
    batch_size : int
        Mini-batch size (default 32).
    max_length : int
        Max token length (default 128).
    shuffle : bool
        Shuffle for training; False for val/test (default True).
    num_workers : int
        Number of worker processes for data loading (default 0 = main
        process only, which is safest on Windows/macOS).

    Returns
    -------
    torch.utils.data.DataLoader
    """
    dataset = YouTubeCommentDataset(
        csv_path=csv_path,
        tokenizer=tokenizer,
        max_length=max_length,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,   # speed up CPU→GPU transfers
        drop_last=False,
    )

    return loader


# ──────────────────────────────────────────────────────────────
# Quick self-test when run as a script
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    # Create a tiny in-memory CSV for testing
    import io
    import csv as _csv

    buffer = io.StringIO()
    writer = _csv.DictWriter(buffer, fieldnames=["comment_text", "label"])
    writer.writeheader()
    writer.writerow({"comment_text": "This video is absolutely amazing!", "label": 2})
    writer.writerow({"comment_text": "Not great, kind of boring", "label": 0})
    writer.writerow({"comment_text": "It was okay I guess", "label": 1})
    buffer.seek(0)

    import tempfile, os
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False)
    tmp.write(buffer.read())
    tmp.close()

    loader = get_dataloader(tmp.name, tokenizer, batch_size=2, shuffle=False)
    for batch in loader:
        print("input_ids shape  :", batch["input_ids"].shape)
        print("attention_mask   :", batch["attention_mask"].shape)
        print("labels           :", batch["label"])
        break

    os.unlink(tmp.name)
    print("dataset.py self-test passed.")
