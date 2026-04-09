"""
test_model.py
-------------
Unit tests for SentimentClassifier — forward pass, save/load, label mapping.
"""

import tempfile
from pathlib import Path

import pytest
import torch

from src.model import ID2LABEL, LABEL2ID, NUM_LABELS, SentimentClassifier


# ──────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def model():
    """Instantiate a fresh SentimentClassifier (CPU, eval mode)."""
    m = SentimentClassifier(model_name="distilbert-base-uncased", num_labels=3)
    m.eval()
    return m


@pytest.fixture(scope="module")
def dummy_inputs():
    """Return a small batch of random token IDs and attention masks."""
    batch_size, seq_len = 4, 32
    input_ids = torch.randint(0, 30522, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
    return input_ids, attention_mask


# ──────────────────────────────────────────────────────────────
# Forward pass
# ──────────────────────────────────────────────────────────────

class TestForwardPass:

    def test_logits_shape(self, model, dummy_inputs):
        """Forward pass without labels should return logits of shape [batch, 3]."""
        input_ids, attention_mask = dummy_inputs
        with torch.no_grad():
            logits = model(input_ids, attention_mask)
        assert logits.shape == (4, NUM_LABELS), (
            f"Expected (4, {NUM_LABELS}), got {logits.shape}"
        )

    def test_logits_are_float(self, model, dummy_inputs):
        """Logits must be floating-point tensors."""
        input_ids, attention_mask = dummy_inputs
        with torch.no_grad():
            logits = model(input_ids, attention_mask)
        assert logits.dtype in (torch.float32, torch.float16, torch.bfloat16)

    def test_forward_with_labels_returns_loss_and_logits(self, model, dummy_inputs):
        """When labels are provided, the model returns (loss, logits)."""
        input_ids, attention_mask = dummy_inputs
        labels = torch.zeros(4, dtype=torch.long)
        with torch.no_grad():
            output = model(input_ids, attention_mask, labels=labels)
        assert isinstance(output, tuple), "Expected a tuple (loss, logits)"
        loss, logits = output
        assert loss.ndim == 0, "Loss should be a scalar"
        assert loss.item() > 0, "Loss should be positive"
        assert logits.shape == (4, NUM_LABELS)

    def test_loss_is_scalar(self, model, dummy_inputs):
        """Loss tensor should be a 0-dim scalar."""
        input_ids, attention_mask = dummy_inputs
        labels = torch.ones(4, dtype=torch.long)
        with torch.no_grad():
            loss, _ = model(input_ids, attention_mask, labels=labels)
        assert loss.shape == torch.Size([])

    def test_single_sample_inference(self, model):
        """Model must handle a batch size of 1."""
        input_ids = torch.randint(0, 30522, (1, 64))
        attention_mask = torch.ones(1, 64, dtype=torch.long)
        with torch.no_grad():
            logits = model(input_ids, attention_mask)
        assert logits.shape == (1, NUM_LABELS)


# ──────────────────────────────────────────────────────────────
# Save / load
# ──────────────────────────────────────────────────────────────

class TestSaveLoad:

    def test_save_creates_directory(self, model, tmp_path):
        """save_model() must create the target directory."""
        save_dir = tmp_path / "model_checkpoint"
        model.save_model(str(save_dir))
        assert save_dir.exists(), "Save directory was not created"

    def test_save_creates_config_file(self, model, tmp_path):
        """save_model() must write a config.json."""
        save_dir = tmp_path / "model_save_test"
        model.save_model(str(save_dir))
        assert (save_dir / "config.json").exists(), "config.json is missing"

    def test_load_model_returns_instance(self, model, tmp_path):
        """load_model() must return a SentimentClassifier instance."""
        save_dir = tmp_path / "model_load_test"
        model.save_model(str(save_dir))
        loaded = SentimentClassifier.load_model(str(save_dir), device="cpu")
        assert isinstance(loaded, SentimentClassifier)

    def test_loaded_model_forward_matches(self, model, tmp_path, dummy_inputs):
        """Loaded model logits must match the original model's logits."""
        save_dir = tmp_path / "model_consistency_test"
        model.save_model(str(save_dir))
        loaded = SentimentClassifier.load_model(str(save_dir), device="cpu")
        loaded.eval()

        input_ids, attention_mask = dummy_inputs
        with torch.no_grad():
            original_logits = model(input_ids, attention_mask)
            loaded_logits = loaded(input_ids, attention_mask)

        assert torch.allclose(original_logits, loaded_logits, atol=1e-5), (
            "Logits differ after save/load"
        )

    def test_load_missing_path_raises(self):
        """load_model() must raise FileNotFoundError for a non-existent path."""
        with pytest.raises(FileNotFoundError):
            SentimentClassifier.load_model("/tmp/does_not_exist_xyz_abc_123")


# ──────────────────────────────────────────────────────────────
# Label mapping
# ──────────────────────────────────────────────────────────────

class TestLabelMapping:

    def test_id2label_coverage(self):
        """ID2LABEL must cover all three classes."""
        assert set(ID2LABEL.keys()) == {0, 1, 2}
        assert set(ID2LABEL.values()) == {"negative", "neutral", "positive"}

    def test_label2id_coverage(self):
        """LABEL2ID must cover all three classes."""
        assert set(LABEL2ID.keys()) == {"negative", "neutral", "positive"}
        assert set(LABEL2ID.values()) == {0, 1, 2}

    def test_mappings_are_inverse(self):
        """ID2LABEL and LABEL2ID must be perfect inverses of each other."""
        for idx, name in ID2LABEL.items():
            assert LABEL2ID[name] == idx

    def test_num_labels(self):
        """NUM_LABELS must equal 3."""
        assert NUM_LABELS == 3
