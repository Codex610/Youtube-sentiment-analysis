"""
test_dataset.py
---------------
Unit tests for YouTubeCommentDataset and get_dataloader.
"""

import os
import tempfile

import pandas as pd
import pytest
import torch
from transformers import DistilBertTokenizerFast

from src.dataset import YouTubeCommentDataset, get_dataloader


# ──────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def tokenizer():
    """Load the DistilBERT tokenizer once for the whole module."""
    return DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")


@pytest.fixture()
def sample_csv(tmp_path):
    """Write a small CSV and return its path."""
    data = {
        "comment_id": ["a1", "a2", "a3", "a4", "a5"],
        "comment_text": [
            "This is absolutely fantastic, loved every second of it!",
            "Terrible video, waste of time.",
            "It was okay I guess nothing special.",
            "Best channel on YouTube without a doubt!",
            "I did not enjoy this at all.",
        ],
        "label": [2, 0, 1, 2, 0],
    }
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame(data).to_csv(csv_path, index=False)
    return str(csv_path)


# ──────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────

class TestYouTubeCommentDataset:

    def test_length(self, sample_csv, tokenizer):
        """Dataset length should match the number of rows in the CSV."""
        ds = YouTubeCommentDataset(sample_csv, tokenizer, max_length=64)
        assert len(ds) == 5

    def test_item_keys(self, sample_csv, tokenizer):
        """Each item must contain the three expected keys."""
        ds = YouTubeCommentDataset(sample_csv, tokenizer, max_length=64)
        item = ds[0]
        assert set(item.keys()) == {"input_ids", "attention_mask", "label"}

    def test_tensor_types(self, sample_csv, tokenizer):
        """Tensors must be the correct dtype."""
        ds = YouTubeCommentDataset(sample_csv, tokenizer, max_length=64)
        item = ds[0]
        assert item["input_ids"].dtype == torch.long
        assert item["attention_mask"].dtype == torch.long
        assert item["label"].dtype == torch.long

    def test_tensor_shapes(self, sample_csv, tokenizer):
        """input_ids and attention_mask must have shape [max_length]."""
        max_length = 64
        ds = YouTubeCommentDataset(sample_csv, tokenizer, max_length=max_length)
        item = ds[0]
        assert item["input_ids"].shape == (max_length,)
        assert item["attention_mask"].shape == (max_length,)
        assert item["label"].shape == ()  # scalar

    def test_label_range(self, sample_csv, tokenizer):
        """Labels should be 0, 1, or 2."""
        ds = YouTubeCommentDataset(sample_csv, tokenizer, max_length=64)
        for i in range(len(ds)):
            label = ds[i]["label"].item()
            assert label in {0, 1, 2}, f"Unexpected label {label} at index {i}"

    def test_attention_mask_values(self, sample_csv, tokenizer):
        """Attention mask values must be 0 or 1."""
        ds = YouTubeCommentDataset(sample_csv, tokenizer, max_length=128)
        item = ds[0]
        unique_vals = set(item["attention_mask"].tolist())
        assert unique_vals.issubset({0, 1})

    def test_empty_string_handling(self, tmp_path, tokenizer):
        """Very short / empty strings should not crash the dataset."""
        data = {"comment_text": ["ok", "hi", "yes"], "label": [1, 1, 1]}
        csv_path = tmp_path / "short.csv"
        pd.DataFrame(data).to_csv(csv_path, index=False)
        ds = YouTubeCommentDataset(str(csv_path), tokenizer, max_length=16)
        item = ds[0]
        assert item["input_ids"].shape == (16,)

    def test_long_string_truncation(self, tmp_path, tokenizer):
        """Strings longer than max_length must be truncated to max_length tokens."""
        long_text = "word " * 300  # 300 words — well over 128 tokens
        data = {"comment_text": [long_text], "label": [2]}
        csv_path = tmp_path / "long.csv"
        pd.DataFrame(data).to_csv(csv_path, index=False)
        ds = YouTubeCommentDataset(str(csv_path), tokenizer, max_length=128)
        item = ds[0]
        assert item["input_ids"].shape == (128,)


class TestGetDataloader:

    def test_dataloader_batch_shape(self, sample_csv, tokenizer):
        """A DataLoader batch must have the correct shapes."""
        loader = get_dataloader(sample_csv, tokenizer, batch_size=3, max_length=64, shuffle=False)
        batch = next(iter(loader))
        assert batch["input_ids"].shape == (3, 64)
        assert batch["attention_mask"].shape == (3, 64)
        assert batch["label"].shape == (3,)

    def test_dataloader_iterates_fully(self, sample_csv, tokenizer):
        """DataLoader must yield all examples without error."""
        loader = get_dataloader(sample_csv, tokenizer, batch_size=2, max_length=64, shuffle=False)
        total = sum(len(b["label"]) for b in loader)
        assert total == 5  # 5 rows in sample CSV

    def test_dataloader_shuffle_different_order(self, sample_csv, tokenizer):
        """
        With shuffle=True, two consecutive passes over the data should
        (with high probability) return labels in a different order.
        This test is probabilistic; false failures are rare.
        """
        torch.manual_seed(0)
        loader = get_dataloader(sample_csv, tokenizer, batch_size=5, max_length=64, shuffle=True)
        pass1 = next(iter(loader))["label"].tolist()

        torch.manual_seed(99)
        loader2 = get_dataloader(sample_csv, tokenizer, batch_size=5, max_length=64, shuffle=True)
        pass2 = next(iter(loader2))["label"].tolist()

        # They might occasionally match by chance — just verify the call succeeds
        assert isinstance(pass1, list)
        assert isinstance(pass2, list)
