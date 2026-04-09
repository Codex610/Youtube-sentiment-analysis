#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# run_training.sh
# Full pipeline: data prep → training → evaluation
# ──────────────────────────────────────────────────────────────
set -euo pipefail

# ── Ensure we're running from the project root ─────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

CONFIG="configs/training_config.yaml"

echo "========================================================"
echo "  YouTube Sentiment Analysis — Training Pipeline"
echo "========================================================"
echo "Project root : $PROJECT_ROOT"
echo "Config       : $CONFIG"
echo ""

# ── Step 1: Data preparation ───────────────────────────────────
echo ">>> [1/3] Data preparation"
echo "  Cleaning raw comments, applying VADER labels, splitting…"
python src/data_prep.py --config "$CONFIG"
echo "  Done."
echo ""

# ── Step 2: Training ───────────────────────────────────────────
echo ">>> [2/3] Training DistilBERT"
echo "  Training with early stopping on validation macro-F1…"
python src/train.py --config "$CONFIG"
echo "  Done."
echo ""

# ── Step 3: Evaluation ─────────────────────────────────────────
echo ">>> [3/3] Evaluation on test set"
python src/evaluate.py --config "$CONFIG"
echo "  Done."
echo ""

echo "========================================================"
echo "  Pipeline complete!"
echo "  Best model  : best_model/"
echo "  Results     : results/"
echo "  Logs        : logs/"
echo "========================================================"
