"""
model.py
--------
DistilBERT-based sentiment classifier with save/load helpers.

Classes
-------
SentimentClassifier  — thin wrapper around DistilBertForSequenceClassification
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
from transformers import DistilBertConfig, DistilBertForSequenceClassification

# ──────────────────────────────────────────────────────────────
# Label vocabulary (single source of truth shared across the project)
# ──────────────────────────────────────────────────────────────

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}
NUM_LABELS = len(LABEL2ID)


# ──────────────────────────────────────────────────────────────
# Model wrapper
# ──────────────────────────────────────────────────────────────

class SentimentClassifier(nn.Module):
    """
    Wraps DistilBertForSequenceClassification for 3-class sentiment.

    The underlying architecture is:
        DistilBERT encoder  →  pre-classifier dense(768, 768) + ReLU
                            →  dropout(0.2)
                            →  classifier dense(768, num_labels)

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier or local path.
        Default: "distilbert-base-uncased"
    num_labels : int
        Number of output classes.  Default: 3
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_labels: int = NUM_LABELS,
    ) -> None:
        super().__init__()

        # Load DistilBERT with a 3-class classification head
        self.model = DistilBertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
        )

        self.num_labels = num_labels

    # ── Forward pass ──────────────────────────────────────────

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        input_ids : LongTensor  [batch, seq_len]
        attention_mask : LongTensor  [batch, seq_len]
        labels : LongTensor  [batch]  (optional; if provided, loss is also returned)

        Returns
        -------
        logits : FloatTensor  [batch, num_labels]
            (or (loss, logits) when labels are supplied)
        """
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

        if labels is not None:
            # output.loss is the CrossEntropyLoss computed inside HuggingFace
            return output.loss, output.logits
        return output.logits

    # ── Persistence helpers ────────────────────────────────────

    def save_model(self, path: str) -> None:
        """
        Save the model and tokenizer config to ``path``.

        Parameters
        ----------
        path : str
            Directory to save into (created if necessary).
        """
        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)

        # save_pretrained writes config.json + pytorch_model.bin (or safetensors)
        self.model.save_pretrained(str(save_dir))
        print(f"Model saved → {save_dir}")

    @classmethod
    def load_model(cls, path: str, device="cpu") -> "SentimentClassifier":
        """
        Load a previously saved SentimentClassifier from ``path``.

        Parameters
        ----------
        path : str
            Directory produced by save_model().
        device : str | torch.device
            Device to load the model onto.

        Returns
        -------
        SentimentClassifier
        """
        load_dir = Path(path)
        if not load_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {load_dir}")

        # Reconstruct wrapper
        instance = cls.__new__(cls)
        nn.Module.__init__(instance)

        instance.model = DistilBertForSequenceClassification.from_pretrained(
            str(load_dir),
            id2label=ID2LABEL,
            label2id=LABEL2ID,
        )
        instance.num_labels = NUM_LABELS
        instance.model.to(device)
        print(f"Model loaded ← {load_dir} (device={device})")
        return instance

    def get_device(self) -> torch.device:
        """Return the device the model parameters currently live on."""
        return next(self.model.parameters()).device


# ──────────────────────────────────────────────────────────────
# Quick self-test
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Instantiating SentimentClassifier…")
    model = SentimentClassifier()
    model.eval()

    # Create dummy inputs
    batch_size, seq_len = 4, 128
    input_ids = torch.randint(0, 30522, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

    with torch.no_grad():
        logits = model(input_ids, attention_mask)

    print(f"Logits shape: {logits.shape}")  # expected: [4, 3]
    assert logits.shape == (batch_size, NUM_LABELS), "Shape mismatch!"
    print("model.py self-test passed.")
