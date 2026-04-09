"""
utils.py
--------
Shared utility functions: seeding, logging, metric computation,
plotting, and time formatting.
"""

import logging
import os
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import precision_recall_fscore_support


# ──────────────────────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)

    # PyTorch (CPU + GPU)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Ensure deterministic cuDNN behavior (may slow training slightly)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    os.environ["PYTHONHASHSEED"] = str(seed)


# ──────────────────────────────────────────────────────────────
# Logger factory
# ──────────────────────────────────────────────────────────────

def get_logger(name: str, log_file: str | None = None) -> logging.Logger:
    """
    Return a configured logger that writes to both stdout and,
    optionally, a log file.

    Parameters
    ----------
    name : str
        Logger name (usually __name__).
    log_file : str | None
        Path to a log file.  The parent directory is created if needed.

    Returns
    -------
    logging.Logger
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers when the function is called multiple times
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# ──────────────────────────────────────────────────────────────
# Metric computation
# ──────────────────────────────────────────────────────────────

def compute_metrics(
    preds: list[int] | np.ndarray,
    labels: list[int] | np.ndarray,
) -> dict:
    """
    Compute per-class and aggregated precision, recall, and F1.

    Parameters
    ----------
    preds : array-like of int
        Predicted class indices.
    labels : array-like of int
        True class indices.

    Returns
    -------
    dict with keys:
        precision_per_class, recall_per_class, f1_per_class,
        macro_f1, weighted_f1
    """
    preds = np.array(preds)
    labels = np.array(labels)

    # Per-class metrics (zero_division=0 avoids warnings for empty classes)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average=None, zero_division=0
    )

    # Macro and weighted aggregates
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )

    return {
        "precision_per_class": precision.tolist(),
        "recall_per_class": recall.tolist(),
        "f1_per_class": f1.tolist(),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
    }


# ──────────────────────────────────────────────────────────────
# Training curve plotting
# ──────────────────────────────────────────────────────────────

def plot_training_curves(
    train_losses: list[float],
    val_losses: list[float],
    val_f1s: list[float],
    save_path: str = "results/training_curves.png",
) -> None:
    """
    Plot and save training/validation loss and validation macro-F1 curves.

    Parameters
    ----------
    train_losses : list[float]
        Training loss per epoch.
    val_losses : list[float]
        Validation loss per epoch.
    val_f1s : list[float]
        Validation macro-F1 per epoch.
    save_path : str
        Destination PNG path (parent dir is created if needed).
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(train_losses) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ---- Loss subplot ----
    axes[0].plot(epochs, train_losses, "b-o", label="Train Loss")
    axes[0].plot(epochs, val_losses, "r-o", label="Val Loss")
    axes[0].set_title("Training & Validation Loss", fontsize=14)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # ---- F1 subplot ----
    axes[1].plot(epochs, val_f1s, "g-o", label="Val Macro-F1")
    axes[1].set_title("Validation Macro-F1", fontsize=14)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Training curves saved → {save_path}")


# ──────────────────────────────────────────────────────────────
# Time formatting
# ──────────────────────────────────────────────────────────────

def format_time(seconds: float) -> str:
    """
    Convert a duration in seconds to hh:mm:ss string.

    Parameters
    ----------
    seconds : float
        Duration in seconds.

    Returns
    -------
    str
        Formatted string, e.g. "01:23:45".
    """
    seconds = int(seconds)
    hh = seconds // 3600
    mm = (seconds % 3600) // 60
    ss = seconds % 60
    return f"{hh:02d}:{mm:02d}:{ss:02d}"
