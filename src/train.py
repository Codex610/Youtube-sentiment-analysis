"""
train.py
--------
Fine-tunes DistilBERT on the processed YouTube comment dataset.

Features
--------
- AdamW optimiser with linear warmup + decay schedule
- Early stopping on validation macro-F1 (patience configurable)
- Per-epoch checkpoints + best-model save
- Full logging to logs/train_log.txt
- Seeded for reproducibility

Usage:
    python src/train.py --config configs/training_config.yaml
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import yaml
from torch.optim import AdamW
from transformers import DistilBertTokenizerFast, get_linear_schedule_with_warmup
from tqdm import tqdm

# Project imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import get_dataloader
from src.model import SentimentClassifier
from src.utils import (
    compute_metrics,
    format_time,
    get_logger,
    plot_training_curves,
    set_seed,
)


# ──────────────────────────────────────────────────────────────
# Argument parsing
# ──────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train DistilBERT sentiment model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to YAML training config",
    )
    return parser.parse_args()


# ──────────────────────────────────────────────────────────────
# One training epoch
# ──────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, scheduler, device, logger):
    """Run one full pass over the training DataLoader.

    Returns
    -------
    float  average training loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch in tqdm(loader, desc="  Training", leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        # Forward pass — loss is computed inside the HuggingFace model
        loss, _logits = model(input_ids, attention_mask, labels=labels)

        loss.backward()

        # Gradient clipping prevents exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


# ──────────────────────────────────────────────────────────────
# Validation
# ──────────────────────────────────────────────────────────────

def evaluate(model, loader, device):
    """Run inference on a DataLoader and return loss + metrics.

    Returns
    -------
    tuple[float, dict]  (average loss, metrics dict from compute_metrics)
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    num_batches = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc="  Evaluating", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            loss, logits = model(input_ids, attention_mask, labels=labels)

            preds = torch.argmax(logits, dim=1)

            total_loss += loss.item()
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    metrics = compute_metrics(all_preds, all_labels)
    return avg_loss, metrics


# ──────────────────────────────────────────────────────────────
# Main training loop
# ──────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Load config ───────────────────────────────────────────
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # ── Setup ─────────────────────────────────────────────────
    set_seed(cfg["seed"])
    logger = get_logger(__name__, cfg["log_path"])
    logger.info("Config: %s", cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # ── Tokenizer ─────────────────────────────────────────────
    logger.info("Loading tokenizer: %s", cfg["model_name"])
    tokenizer = DistilBertTokenizerFast.from_pretrained(cfg["model_name"])

    # ── DataLoaders ───────────────────────────────────────────
    logger.info("Building DataLoaders…")
    train_loader = get_dataloader(
        csv_path=cfg["train_path"],
        tokenizer=tokenizer,
        batch_size=cfg["batch_size"],
        max_length=cfg["max_length"],
        shuffle=True,
    )
    val_loader = get_dataloader(
        csv_path=cfg["val_path"],
        tokenizer=tokenizer,
        batch_size=cfg["batch_size"],
        max_length=cfg["max_length"],
        shuffle=False,
    )

    logger.info("Train batches: %d | Val batches: %d", len(train_loader), len(val_loader))

    # ── Model ─────────────────────────────────────────────────
    logger.info("Initialising model…")
    model = SentimentClassifier(
        model_name=cfg["model_name"],
        num_labels=cfg["num_labels"],
    )
    model.to(device)

    # ── Optimiser ─────────────────────────────────────────────
    optimizer = AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )

    # ── Scheduler: linear warmup then linear decay ─────────────
    total_steps = len(train_loader) * cfg["num_epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=cfg["warmup_steps"],
        num_training_steps=total_steps,
    )

    logger.info(
        "Optimiser: AdamW | lr=%s | total_steps=%d | warmup=%d",
        cfg["learning_rate"], total_steps, cfg["warmup_steps"],
    )

    # ── Checkpoint directory ───────────────────────────────────
    checkpoint_dir = Path(cfg["checkpoint_path"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_model_dir = Path(cfg["best_model_path"])
    best_model_dir.mkdir(parents=True, exist_ok=True)

    # ── Training state ─────────────────────────────────────────
    best_val_f1 = -1.0
    patience_counter = 0
    train_losses, val_losses, val_f1s = [], [], []

    logger.info("Starting training for up to %d epochs…", cfg["num_epochs"])
    training_start = time.time()

    for epoch in range(1, cfg["num_epochs"] + 1):
        epoch_start = time.time()
        logger.info("=" * 60)
        logger.info("Epoch %d / %d", epoch, cfg["num_epochs"])

        # ── Train ─────────────────────────────────────────────
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device, logger)

        # ── Validate ──────────────────────────────────────────
        val_loss, val_metrics = evaluate(model, val_loader, device)
        val_macro_f1 = val_metrics["macro_f1"]

        # ── Logging ───────────────────────────────────────────
        elapsed = format_time(time.time() - epoch_start)
        logger.info(
            "Epoch %d | train_loss=%.4f | val_loss=%.4f | val_macro_f1=%.4f | time=%s",
            epoch, train_loss, val_loss, val_macro_f1, elapsed,
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_f1s.append(val_macro_f1)

        # ── Epoch checkpoint ──────────────────────────────────
        epoch_ckpt_dir = checkpoint_dir / f"epoch_{epoch}"
        model.save_model(str(epoch_ckpt_dir))
        # Also save the tokenizer alongside the model
        tokenizer.save_pretrained(str(epoch_ckpt_dir))
        logger.info("Checkpoint saved → %s", epoch_ckpt_dir)

        # ── Best model update ─────────────────────────────────
        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            patience_counter = 0
            model.save_model(str(best_model_dir))
            tokenizer.save_pretrained(str(best_model_dir))
            logger.info("✓ New best val macro-F1=%.4f → saved to %s", best_val_f1, best_model_dir)
        else:
            patience_counter += 1
            logger.info(
                "No improvement. Patience: %d / %d",
                patience_counter, cfg["early_stopping_patience"],
            )

        # ── Early stopping ────────────────────────────────────
        if patience_counter >= cfg["early_stopping_patience"]:
            logger.info("Early stopping triggered at epoch %d.", epoch)
            break

    total_time = format_time(time.time() - training_start)
    logger.info("Training complete in %s. Best val macro-F1: %.4f", total_time, best_val_f1)

    # ── Plot training curves ───────────────────────────────────
    plot_training_curves(train_losses, val_losses, val_f1s)

    logger.info("Artifacts saved to results/  ·  Best model at %s", best_model_dir)


if __name__ == "__main__":
    main()
