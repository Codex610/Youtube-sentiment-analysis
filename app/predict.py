"""
predict.py
----------
SentimentPredictor class that loads the model once at startup and
provides a fast predict() method used by the API endpoint.

Target latency: < 120 ms per single comment on CPU.
"""

import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import DistilBertTokenizerFast

from app.config import settings
from app.schemas import PredictResponse
from src.model import ID2LABEL, SentimentClassifier


class SentimentPredictor:
    """
    Loads a fine-tuned DistilBERT model and exposes a predict() method.

    Parameters
    ----------
    model_path : str
        Directory containing the saved model (config.json + weights).
    device : str
        'cuda' or 'cpu'.
    max_length : int
        Tokenisation max length (must match training config).
    """

    def __init__(
        self,
        model_path: str = settings.MODEL_PATH,
        device: str = settings.DEVICE,
        max_length: int = settings.MAX_LENGTH,
    ) -> None:
        self.device = torch.device(device)
        self.max_length = max_length
        self._model_loaded = False

        model_dir = Path(model_path)
        if not model_dir.exists():
            raise FileNotFoundError(
                f"Model directory not found: {model_dir}. "
                "Run training first or mount the best_model/ volume."
            )

        # ── Load tokenizer ─────────────────────────────────────
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(str(model_dir))

        # ── Load model ─────────────────────────────────────────
        self.model = SentimentClassifier.load_model(
            path=str(model_dir), device=self.device
        )
        self.model.eval()
        self._model_loaded = True

        print(
            f"SentimentPredictor ready | device={self.device} | "
            f"max_length={self.max_length}"
        )

    # ── Preprocessing ──────────────────────────────────────────

    def preprocess(self, text: str) -> dict[str, torch.Tensor]:
        """
        Tokenise a single text string and return tensors ready for inference.

        Parameters
        ----------
        text : str
            Raw comment text.

        Returns
        -------
        dict with 'input_ids' and 'attention_mask' tensors of shape [1, max_length]
        on the correct device.
        """
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].to(self.device),
            "attention_mask": encoding["attention_mask"].to(self.device),
        }

    # ── Inference ──────────────────────────────────────────────

    @torch.no_grad()
    def predict(self, text: str) -> PredictResponse:
        """
        Run end-to-end sentiment prediction on a single comment.

        Parameters
        ----------
        text : str
            The YouTube comment to classify.

        Returns
        -------
        PredictResponse
            label, confidence, per-class scores, and inference_time_ms.
        """
        t0 = time.perf_counter()

        # Tokenise
        inputs = self.preprocess(text)

        # Forward pass
        logits = self.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )  # [1, 3]

        # Softmax probabilities
        probs = F.softmax(logits, dim=1).squeeze(0)  # [3]

        # Predicted class
        pred_idx = int(torch.argmax(probs).item())
        confidence = float(probs[pred_idx].item())
        label = ID2LABEL[pred_idx]

        # All class scores
        scores = {
            ID2LABEL[i]: round(float(probs[i].item()), 6)
            for i in range(len(ID2LABEL))
        }

        inference_ms = (time.perf_counter() - t0) * 1000.0

        return PredictResponse(
            label=label,
            confidence=round(confidence, 6),
            scores=scores,
            inference_time_ms=round(inference_ms, 3),
        )

    @property
    def model_loaded(self) -> bool:
        """True if the model was successfully loaded."""
        return self._model_loaded

    @property
    def device_str(self) -> str:
        """Human-readable device string."""
        return str(self.device)
