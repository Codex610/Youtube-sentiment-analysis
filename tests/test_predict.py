"""
test_predict.py
---------------
Unit tests for SentimentPredictor.

NOTE: These tests require a trained model in best_model/.
They are skipped automatically if that directory is absent
(e.g. during CI before training has run).
"""

import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from app.schemas import PredictResponse

# ──────────────────────────────────────────────────────────────
# Skip guard — skip all tests if best_model/ doesn't exist
# ──────────────────────────────────────────────────────────────

MODEL_EXISTS = Path("best_model/config.json").exists()
pytestmark = pytest.mark.skipif(
    not MODEL_EXISTS,
    reason="best_model/ not found — run training first",
)


# ──────────────────────────────────────────────────────────────
# Fixture
# ──────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def predictor():
    """Load SentimentPredictor once for the entire module."""
    from app.predict import SentimentPredictor
    return SentimentPredictor(model_path="best_model/", device="cpu", max_length=128)


# ──────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────

class TestSentimentPredictorLoad:

    def test_loads_without_error(self, predictor):
        """SentimentPredictor must initialise without raising."""
        assert predictor is not None

    def test_model_loaded_flag(self, predictor):
        """model_loaded property must be True after successful load."""
        assert predictor.model_loaded is True

    def test_device_attribute(self, predictor):
        """device_str must be a non-empty string."""
        assert isinstance(predictor.device_str, str)
        assert len(predictor.device_str) > 0


class TestPredict:

    def test_returns_predict_response(self, predictor):
        """predict() must return a PredictResponse instance."""
        result = predictor.predict("This video is absolutely amazing!")
        assert isinstance(result, PredictResponse)

    def test_label_is_valid(self, predictor):
        """label field must be one of the three known classes."""
        result = predictor.predict("I love this channel so much.")
        assert result.label in {"positive", "negative", "neutral"}

    def test_confidence_in_range(self, predictor):
        """confidence must be in [0, 1]."""
        result = predictor.predict("Great content as always!")
        assert 0.0 <= result.confidence <= 1.0

    def test_scores_keys(self, predictor):
        """scores dict must contain exactly the three class keys."""
        result = predictor.predict("This was okay I guess.")
        assert set(result.scores.keys()) == {"positive", "neutral", "negative"}

    def test_scores_sum_to_one(self, predictor):
        """Softmax scores must sum to approximately 1.0."""
        result = predictor.predict("Not the best video honestly.")
        total = sum(result.scores.values())
        assert abs(total - 1.0) < 1e-4, f"Scores sum to {total}, expected ~1.0"

    def test_confidence_matches_max_score(self, predictor):
        """confidence must equal the score of the predicted label."""
        result = predictor.predict("Absolutely terrible, I hated every minute.")
        assert abs(result.confidence - result.scores[result.label]) < 1e-5

    def test_inference_time_positive(self, predictor):
        """inference_time_ms must be a positive number."""
        result = predictor.predict("Just a regular comment.")
        assert result.inference_time_ms > 0

    def test_inference_time_under_120ms(self, predictor):
        """Single-sample CPU inference must complete in under 120 ms."""
        result = predictor.predict("Another short comment here.")
        assert result.inference_time_ms < 120.0, (
            f"Inference took {result.inference_time_ms:.1f} ms, expected < 120 ms"
        )


class TestEdgeCases:

    def test_very_short_text(self, predictor):
        """predict() must handle very short (1-word) inputs without error."""
        result = predictor.predict("Wow")
        assert result.label in {"positive", "negative", "neutral"}

    def test_very_long_text(self, predictor):
        """predict() must truncate text longer than max_length without crashing."""
        long_text = "really great video " * 200  # ~3200 words
        result = predictor.predict(long_text)
        assert result.label in {"positive", "negative", "neutral"}

    def test_text_with_special_characters(self, predictor):
        """predict() must handle comments with emojis and special characters."""
        result = predictor.predict("Love this!! 🔥🔥🔥 #amazing @bestchannel")
        assert result.label in {"positive", "negative", "neutral"}

    def test_numeric_only_text(self, predictor):
        """predict() must not crash on numeric-only input."""
        result = predictor.predict("12345 6789 0")
        assert result.label in {"positive", "negative", "neutral"}

    def test_repeated_calls_consistency(self, predictor):
        """Repeated calls with the same text must return the same label."""
        text = "This is a wonderfully made video."
        result1 = predictor.predict(text)
        result2 = predictor.predict(text)
        assert result1.label == result2.label
        assert abs(result1.confidence - result2.confidence) < 1e-5
