#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# run_evaluation.sh
# Evaluates the best DistilBERT model and both baselines,
# then saves comparison results to results/baseline_comparison.csv
# ──────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

CONFIG="configs/training_config.yaml"

echo "========================================================"
echo "  Evaluation & Baseline Comparison"
echo "========================================================"

# ── DistilBERT evaluation ──────────────────────────────────────
echo ""
echo ">>> [1/3] DistilBERT (best model) evaluation"
python src/evaluate.py --config "$CONFIG"

# ── TF-IDF + Logistic Regression baseline ─────────────────────
echo ""
echo ">>> [2/3] TF-IDF + Logistic Regression baseline"
python baselines/tfidf_logreg.py \
    --train data/processed/train.csv \
    --test  data/processed/test.csv \
    --results results/baseline_comparison.csv

# ── LSTM baseline ──────────────────────────────────────────────
echo ""
echo ">>> [3/3] LSTM baseline"
python baselines/lstm_baseline.py \
    --train data/processed/train.csv \
    --test  data/processed/test.csv \
    --results results/baseline_comparison.csv

echo ""
echo "========================================================"
echo "  Baseline comparison saved → results/baseline_comparison.csv"
echo "========================================================"
