"""
evaluate.py
-----------
Loads the best model and evaluates it on the test set.
Also runs 5-fold cross-validation and baseline comparison.

Usage:
    python src/evaluate.py --config configs/training_config.yaml
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import yaml
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from transformers import DistilBertTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import get_dataloader, YouTubeCommentDataset
from src.model import ID2LABEL, SentimentClassifier
from src.utils import compute_metrics, get_logger, set_seed


# ──────────────────────────────────────────────────────────────
# Args
# ──────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DistilBERT sentiment model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to YAML config",
    )
    return parser.parse_args()


# ──────────────────────────────────────────────────────────────
# Inference on a DataLoader
# ──────────────────────────────────────────────────────────────

def run_inference(model, loader, device):
    """Collect all predictions and true labels from a DataLoader."""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"]

            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=1).cpu().tolist()

            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    return all_preds, all_labels


# ──────────────────────────────────────────────────────────────
# Confusion matrix plot
# ──────────────────────────────────────────────────────────────

def save_confusion_matrix(preds, labels, save_path: str):
    """Plot and save a normalised confusion matrix."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    class_names = [ID2LABEL[i] for i in sorted(ID2LABEL.keys())]
    cm = confusion_matrix(labels, preds, normalize="true")

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title("Confusion Matrix (Normalised)", fontsize=14)
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved → {save_path}")


# ──────────────────────────────────────────────────────────────
# 5-fold stratified cross-validation (on combined train+val data)
# ──────────────────────────────────────────────────────────────

def run_cross_validation(
    cfg: dict,
    tokenizer: DistilBertTokenizerFast,
    device: torch.device,
    logger,
    n_splits: int = 5,
) -> tuple[float, float]:
    """
    Train/evaluate model on n_splits stratified folds of combined
    train + val data.

    Returns
    -------
    (mean_f1, std_f1)
    """
    logger.info("Starting %d-fold cross-validation…", n_splits)

    # Load and combine train + val sets
    train_df = pd.read_csv(cfg["train_path"])
    val_df = pd.read_csv(cfg["val_path"])
    combined_df = pd.concat([train_df, val_df], ignore_index=True)
    combined_df.dropna(subset=["comment_text", "label"], inplace=True)

    texts = combined_df["comment_text"].astype(str).tolist()
    labels = combined_df["label"].astype(int).tolist()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg["seed"])
    fold_f1s = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(texts, labels), start=1):
        logger.info("  Fold %d / %d", fold, n_splits)

        # Build fold DataFrames and save to temp CSVs
        fold_train = combined_df.iloc[train_idx]
        fold_val = combined_df.iloc[val_idx]

        tmp_train = f"/tmp/fold_train_{fold}.csv"
        tmp_val = f"/tmp/fold_val_{fold}.csv"
        fold_train.to_csv(tmp_train, index=False)
        fold_val.to_csv(tmp_val, index=False)

        # Build loaders
        train_loader = get_dataloader(tmp_train, tokenizer, batch_size=cfg["batch_size"],
                                       max_length=cfg["max_length"], shuffle=True)
        val_loader = get_dataloader(tmp_val, tokenizer, batch_size=cfg["batch_size"],
                                     max_length=cfg["max_length"], shuffle=False)

        # Fresh model per fold
        fold_model = SentimentClassifier(
            model_name=cfg["model_name"], num_labels=cfg["num_labels"]
        ).to(device)

        from torch.optim import AdamW
        from transformers import get_linear_schedule_with_warmup

        optimizer = AdamW(fold_model.parameters(), lr=cfg["learning_rate"],
                          weight_decay=cfg["weight_decay"])
        total_steps = len(train_loader) * 2  # 2 epochs per fold to keep runtime reasonable
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=100, num_training_steps=total_steps
        )

        # Train for 2 epochs
        for _epoch in range(2):
            fold_model.train()
            for batch in train_loader:
                iids = batch["input_ids"].to(device)
                amask = batch["attention_mask"].to(device)
                lbls = batch["label"].to(device)
                optimizer.zero_grad()
                loss, _ = fold_model(iids, amask, labels=lbls)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(fold_model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

        # Evaluate fold
        preds, lbls = run_inference(fold_model, val_loader, device)
        metrics = compute_metrics(preds, lbls)
        fold_f1s.append(metrics["macro_f1"])
        logger.info("  Fold %d macro-F1: %.4f", fold, metrics["macro_f1"])

        # Free GPU memory
        del fold_model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    mean_f1 = float(np.mean(fold_f1s))
    std_f1 = float(np.std(fold_f1s))
    logger.info("Cross-validation: %.4f ± %.4f (mean ± std macro-F1)", mean_f1, std_f1)
    return mean_f1, std_f1


# ──────────────────────────────────────────────────────────────
# Baseline comparison
# ──────────────────────────────────────────────────────────────

def load_baseline_results() -> dict:
    """
    Try to import and run both baselines, returning their macro-F1 scores.
    Falls back gracefully if baselines haven't been run yet.
    """
    results = {}

    # TF-IDF + Logistic Regression
    try:
        from baselines.tfidf_logreg import run_tfidf_logreg
        tfidf_f1 = run_tfidf_logreg()
        results["TF-IDF + LogReg"] = tfidf_f1
    except Exception as e:
        results["TF-IDF + LogReg"] = "N/A"

    # LSTM
    try:
        from baselines.lstm_baseline import run_lstm
        lstm_f1 = run_lstm()
        results["LSTM"] = lstm_f1
    except Exception as e:
        results["LSTM"] = "N/A"

    return results


def save_baseline_comparison(
    distilbert_f1: float,
    cv_mean: float,
    cv_std: float,
    baseline_results: dict,
    save_path: str,
):
    """Write a CSV comparison table of all models."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    rows = [
        {"Model": "DistilBERT (test)", "Macro-F1": f"{distilbert_f1:.4f}", "Notes": "Single test set"},
        {"Model": "DistilBERT (5-fold CV)", "Macro-F1": f"{cv_mean:.4f} ± {cv_std:.4f}", "Notes": "Mean ± Std"},
    ]
    for model_name, f1 in baseline_results.items():
        rows.append({"Model": model_name, "Macro-F1": str(f1), "Notes": "Baseline"})

    with open(save_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Model", "Macro-F1", "Notes"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Baseline comparison saved → {save_path}")


# ──────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    logger = get_logger(__name__, "logs/eval_log.txt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # ── Load tokenizer + model ─────────────────────────────────
    best_model_path = cfg["best_model_path"]
    logger.info("Loading best model from %s", best_model_path)

    tokenizer = DistilBertTokenizerFast.from_pretrained(best_model_path)
    model = SentimentClassifier.load_model(best_model_path, device=device)
    model.to(device)

    # ── Test set evaluation ────────────────────────────────────
    logger.info("Evaluating on test set: %s", cfg["test_path"])
    test_loader = get_dataloader(
        csv_path=cfg["test_path"],
        tokenizer=tokenizer,
        batch_size=cfg["batch_size"],
        max_length=cfg["max_length"],
        shuffle=False,
    )

    preds, labels = run_inference(model, test_loader, device)
    metrics = compute_metrics(preds, labels)

    # ── Classification report ──────────────────────────────────
    class_names = [ID2LABEL[i] for i in sorted(ID2LABEL.keys())]
    report = classification_report(labels, preds, target_names=class_names)
    print("\n=== Classification Report ===")
    print(report)

    report_path = "results/classification_report.txt"
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        f.write("DistilBERT Sentiment Classifier — Test Set\n")
        f.write("=" * 50 + "\n\n")
        f.write(report)
    logger.info("Classification report saved → %s", report_path)

    logger.info(
        "Test metrics | macro_f1=%.4f | weighted_f1=%.4f",
        metrics["macro_f1"], metrics["weighted_f1"],
    )

    # ── Confusion matrix ───────────────────────────────────────
    save_confusion_matrix(preds, labels, "results/confusion_matrix.png")

    # ── 5-fold cross-validation ────────────────────────────────
    cv_mean, cv_std = run_cross_validation(cfg, tokenizer, device, logger)

    # ── Baselines ─────────────────────────────────────────────
    logger.info("Loading baseline results…")
    baseline_results = load_baseline_results()

    # ── Comparison table ───────────────────────────────────────
    save_baseline_comparison(
        distilbert_f1=metrics["macro_f1"],
        cv_mean=cv_mean,
        cv_std=cv_std,
        baseline_results=baseline_results,
        save_path="results/baseline_comparison.csv",
    )

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
