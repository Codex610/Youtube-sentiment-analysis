# ──────────────────────────────────────────────────────────────
# Production Dockerfile
# Base image: slim Python 3.10 for a smaller final layer
# ──────────────────────────────────────────────────────────────

FROM python:3.11-slim

# Set working directory inside the container
WORKDIR /app

# ── System deps ────────────────────────────────────────────────
# libgomp1 is required by some torch / numpy binaries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── Python deps ────────────────────────────────────────────────
# Copy only requirements first to leverage Docker layer cache:
# if requirements.txt doesn't change, this layer won't be rebuilt
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ── Application code ───────────────────────────────────────────
# Copy the saved model weights
COPY best_model/ ./best_model/

# Copy the FastAPI application package
COPY app/ ./app/

# Copy the src package (needed by app/predict.py → src/model.py)
COPY src/ ./src/

# Copy YAML configs
COPY configs/ ./configs/

# ── Runtime config ─────────────────────────────────────────────
# Expose the API port
EXPOSE 8000

# Disable Python output buffering so logs appear immediately
ENV PYTHONUNBUFFERED=1

# Healthcheck: poll /health every 30 s; allow 60 s start-up time
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# ── Entrypoint ─────────────────────────────────────────────────
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--log-level", "info"]
