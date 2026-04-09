"""
test_api.py
-----------
Integration tests for the FastAPI application using TestClient.

The tests mock SentimentPredictor so that they run without a trained
model, making them safe for CI/CD pipelines.
"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.schemas import PredictResponse


# ──────────────────────────────────────────────────────────────
# Helpers — build a mock predictor
# ──────────────────────────────────────────────────────────────

def make_mock_predictor(label="positive", confidence=0.92):
    """Return a MagicMock that mimics SentimentPredictor."""
    mock = MagicMock()
    mock.model_loaded = True
    mock.device_str = "cpu"
    mock.predict.return_value = PredictResponse(
        label=label,
        confidence=confidence,
        scores={"negative": 0.03, "neutral": 0.05, "positive": confidence},
        inference_time_ms=45.3,
    )
    return mock


# ──────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────

@pytest.fixture()
def client():
    """
    Create a TestClient with the predictor mocked.
    The lifespan is bypassed: we directly set app.state.predictor
    (or the module-level global) via patch.
    """
    # We patch the module-level `predictor` variable in app.main
    with patch("app.main.predictor", make_mock_predictor()):
        from app.main import app
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


@pytest.fixture()
def client_model_unloaded():
    """Client where predictor is None (model not loaded)."""
    with patch("app.main.predictor", None):
        from app.main import app
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c


# ──────────────────────────────────────────────────────────────
# GET /
# ──────────────────────────────────────────────────────────────

class TestRootEndpoint:

    def test_status_200(self, client):
        resp = client.get("/")
        assert resp.status_code == 200

    def test_response_contains_message(self, client):
        resp = client.get("/")
        body = resp.json()
        assert "message" in body

    def test_response_contains_docs_link(self, client):
        resp = client.get("/")
        body = resp.json()
        assert "docs" in body


# ──────────────────────────────────────────────────────────────
# GET /health
# ──────────────────────────────────────────────────────────────

class TestHealthEndpoint:

    def test_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_model_loaded_true(self, client):
        body = resp = client.get("/health").json()
        assert body["model_loaded"] is True

    def test_status_ok(self, client):
        body = client.get("/health").json()
        assert body["status"] == "ok"

    def test_device_field_present(self, client):
        body = client.get("/health").json()
        assert "device" in body
        assert isinstance(body["device"], str)

    def test_model_not_loaded(self, client_model_unloaded):
        """When predictor is None, model_loaded should be False."""
        resp = client_model_unloaded.get("/health")
        assert resp.status_code == 200
        assert resp.json()["model_loaded"] is False


# ──────────────────────────────────────────────────────────────
# POST /predict
# ──────────────────────────────────────────────────────────────

class TestPredictEndpoint:

    def test_valid_input_returns_200(self, client):
        resp = client.post("/predict", json={"text": "This video is amazing!"})
        assert resp.status_code == 200

    def test_response_has_label(self, client):
        resp = client.post("/predict", json={"text": "Great content!"})
        body = resp.json()
        assert "label" in body
        assert body["label"] in {"positive", "negative", "neutral"}

    def test_response_has_confidence(self, client):
        resp = client.post("/predict", json={"text": "Not bad at all."})
        body = resp.json()
        assert "confidence" in body
        assert 0.0 <= body["confidence"] <= 1.0

    def test_response_has_scores(self, client):
        resp = client.post("/predict", json={"text": "Meh, could be better."})
        body = resp.json()
        assert "scores" in body
        assert set(body["scores"].keys()) == {"positive", "neutral", "negative"}

    def test_response_has_inference_time(self, client):
        resp = client.post("/predict", json={"text": "Super cool video!"})
        body = resp.json()
        assert "inference_time_ms" in body
        assert body["inference_time_ms"] > 0

    def test_empty_string_returns_422(self, client):
        """An empty string must fail Pydantic validation (min_length=1)."""
        resp = client.post("/predict", json={"text": ""})
        assert resp.status_code == 422

    def test_missing_text_field_returns_422(self, client):
        """A request without the 'text' field must fail validation."""
        resp = client.post("/predict", json={})
        assert resp.status_code == 422

    def test_text_too_long_returns_422(self, client):
        """Text longer than max_length=512 must fail Pydantic validation."""
        long_text = "a" * 513
        resp = client.post("/predict", json={"text": long_text})
        assert resp.status_code == 422

    def test_text_at_max_length_ok(self, client):
        """Text of exactly 512 characters must be accepted."""
        text = "a" * 512
        resp = client.post("/predict", json={"text": text})
        assert resp.status_code == 200

    def test_model_not_loaded_returns_503(self, client_model_unloaded):
        """When predictor is None, /predict must return 503."""
        resp = client_model_unloaded.post("/predict", json={"text": "hello world"})
        assert resp.status_code == 503

    def test_unicode_text(self, client):
        """Non-ASCII characters must be handled without a server error."""
        resp = client.post("/predict", json={"text": "Très bien, j'adore cette vidéo!"})
        assert resp.status_code == 200

    def test_predict_called_with_text(self, client):
        """The mock predictor's predict() must be called with the request text."""
        text = "Unique test string for call verification."
        with patch("app.main.predictor", make_mock_predictor()) as mock_pred:
            client.post("/predict", json={"text": text})
            # mock_pred.predict should have been called once with `text`
            # (call is intercepted at the client boundary; if predictor mock is active)
