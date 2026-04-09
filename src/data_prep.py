"""
data_prep.py
------------
Loads raw YouTube comments, cleans text, auto-labels with VADER,
and performs a stratified train/val/test split.

Usage:
    python src/data_prep.py --config configs/training_config.yaml
    # or specify paths directly:
    python src/data_prep.py --input data/raw/youtube_comments.csv \
                             --output-dir data/processed/
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Make sure src/ is importable when called directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import get_logger, set_seed

logger = get_logger(__name__, "logs/data_prep.log")


# ──────────────────────────────────────────────────────────────
# Text cleaning
# ──────────────────────────────────────────────────────────────

# Compiled regex patterns for speed
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)
_SPECIAL_RE = re.compile(r"[^a-zA-Z0-9\s\.,!?'\"-]")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """
    Apply a cleaning pipeline to a raw comment string:
    1. Strip HTML tags
    2. Remove URLs
    3. Remove emoji
    4. Remove non-alphanumeric characters (keep basic punctuation)
    5. Collapse multiple whitespace into single spaces
    6. Strip leading/trailing whitespace
    """
    if not isinstance(text, str):
        return ""
    text = _HTML_RE.sub(" ", text)          # remove HTML tags
    text = _URL_RE.sub(" ", text)           # remove URLs
    text = _EMOJI_RE.sub(" ", text)         # remove emoji
    text = _SPECIAL_RE.sub(" ", text)       # remove special characters
    text = _WHITESPACE_RE.sub(" ", text)    # collapse whitespace
    return text.strip()


# ──────────────────────────────────────────────────────────────
# VADER labelling
# ──────────────────────────────────────────────────────────────

def label_sentiment(compound: float) -> int:
    """
    Convert VADER compound score to 3-class integer label.

    compound >= 0.05  → 2 (positive)
    compound <= -0.05 → 0 (negative)
    else              → 1 (neutral)
    """
    if compound >= 0.05:
        return 2
    elif compound <= -0.05:
        return 0
    else:
        return 1


def add_vader_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Compute VADER compound scores and assign sentiment labels."""
    logger.info("Running VADER sentiment analysis on %d comments…", len(df))
    analyzer = SentimentIntensityAnalyzer()

    # Apply in a vectorised-ish loop (VADER is pure Python, no vectorised API)
    scores = df["comment_text"].apply(
        lambda t: analyzer.polarity_scores(t)["compound"]
    )
    df = df.copy()
    df["compound"] = scores
    df["label"] = df["compound"].apply(label_sentiment)
    return df


# ──────────────────────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────────────────────

def run(input_path: str, output_dir: str, seed: int = 42) -> None:
    set_seed(seed)

    # ── 1. Load raw data ──────────────────────────────────────
    input_path = Path(input_path)
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        sys.exit(1)

    logger.info("Loading raw data from %s", input_path)
    df = pd.read_csv(input_path, dtype=str)
    logger.info("Raw rows: %d", len(df))

    # Keep only the columns we need (gracefully handle missing cols)
    keep_cols = ["comment_id", "video_id", "comment_text", "likes", "timestamp"]
    df = df[[c for c in keep_cols if c in df.columns]].copy()

    # ── 2. Drop rows with missing comment text ─────────────────
    df.dropna(subset=["comment_text"], inplace=True)

    # ── 3. Clean text ──────────────────────────────────────────
    logger.info("Cleaning text…")
    df["comment_text"] = df["comment_text"].apply(clean_text)

    # ── 4. Filter: remove comments with fewer than 3 words ─────
    df = df[df["comment_text"].str.split().str.len() >= 3].copy()
    logger.info("After length filter: %d rows", len(df))

    # ── 5. Drop duplicates on cleaned text ────────────────────
    df.drop_duplicates(subset=["comment_text"], inplace=True)
    logger.info("After deduplication: %d rows", len(df))

    # ── 6. VADER labelling ─────────────────────────────────────
    df = add_vader_labels(df)

    # ── 7. Stratified split: 80 / 10 / 10 ─────────────────────
    logger.info("Performing stratified split (80/10/10)…")

    train_df, temp_df = train_test_split(
        df,
        test_size=0.20,
        random_state=seed,
        stratify=df["label"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_df["label"],
    )

    # ── 8. Save splits ─────────────────────────────────────────
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        out_path = output_dir / f"{split_name}.csv"
        split_df.to_csv(out_path, index=False)
        logger.info("Saved %s → %s (%d rows)", split_name, out_path, len(split_df))

    # ── 9. Print class distributions ──────────────────────────
    label_names = {0: "negative", 1: "neutral", 2: "positive"}
    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        counts = split_df["label"].value_counts().sort_index()
        print(f"\n{split_name.upper()} class distribution:")
        for lbl, cnt in counts.items():
            pct = 100.0 * cnt / len(split_df)
            print(f"  {label_names[lbl]} ({lbl}): {cnt} ({pct:.1f}%)")

    logger.info("Data preparation complete.")


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare YouTube comment dataset")
    parser.add_argument("--config", type=str, help="Path to training_config.yaml")
    parser.add_argument("--input", type=str, help="Path to raw CSV (overrides config)")
    parser.add_argument("--output-dir", type=str, help="Directory for processed CSVs (overrides config)")
    return parser.parse_args()


def main():
    args = parse_args()

    # Default values
    input_path = "data/raw/youtube_comments.csv"
    output_dir = "data/processed/"
    seed = 42

    # Load from YAML config if provided
    if args.config:
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f)
        seed = cfg.get("seed", seed)
        # The config doesn't have input path — use defaults unless overridden

    # CLI overrides
    if args.input:
        input_path = args.input
    if args.output_dir:
        output_dir = args.output_dir

    run(input_path=input_path, output_dir=output_dir, seed=seed)


if __name__ == "__main__":
    main()
