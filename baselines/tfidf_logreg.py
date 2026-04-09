"""
tfidf_logreg.py
---------------
TF-IDF + Logistic Regression baseline for sentiment classification.

Can be imported (run_tfidf_logreg()) or run as a standalone script:
    python baselines/tfidf_logreg.py
"""

import csv
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import ID2LABEL


# ──────────────────────────────────────────────────────────────
# Core logic
# ──────────────────────────────────────────────────────────────

def run_tfidf_logreg(
    train_path: str = "data/processed/train.csv",
    test_path: str = "data/processed/test.csv",
    results_path: str = "results/baseline_comparison.csv",
    max_features: int = 50_000,
    ngram_range: tuple = (1, 2),
    max_iter: int = 1_000,
    C: float = 1.0,
) -> float:
    """
    Train a TF-IDF + LogReg pipeline and report macro-F1.

    Parameters
    ----------
    train_path : str
        Path to train split CSV.
    test_path : str
        Path to test split CSV.
    results_path : str
        Path to append results to (CSV).
    max_features : int
        TF-IDF vocabulary size.
    ngram_range : tuple
        N-gram range for TF-IDF.
    max_iter : int
        Maximum iterations for LogReg solver.
    C : float
        Inverse regularisation strength.

    Returns
    -------
    float  macro-F1 score on the test set.
    """
    # ── Load data ──────────────────────────────────────────────
    print("Loading data…")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_df.dropna(subset=["comment_text", "label"], inplace=True)
    test_df.dropna(subset=["comment_text", "label"], inplace=True)

    X_train = train_df["comment_text"].astype(str).tolist()
    y_train = train_df["label"].astype(int).tolist()
    X_test = test_df["comment_text"].astype(str).tolist()
    y_test = test_df["label"].astype(int).tolist()

    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # ── TF-IDF vectorisation ───────────────────────────────────
    print(f"Fitting TF-IDF (max_features={max_features}, ngrams={ngram_range})…")
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        strip_accents="unicode",
        analyzer="word",
        min_df=2,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # ── Logistic Regression ────────────────────────────────────
    print(f"Training Logistic Regression (max_iter={max_iter}, C={C})…")
    clf = LogisticRegression(
        max_iter=max_iter,
        C=C,
        multi_class="multinomial",
        solver="lbfgs",
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(X_train_vec, y_train)

    # ── Evaluate ───────────────────────────────────────────────
    y_pred = clf.predict(X_test_vec)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    class_names = [ID2LABEL[i] for i in sorted(ID2LABEL.keys())]
    report = classification_report(y_test, y_pred, target_names=class_names, zero_division=0)

    print("\n=== TF-IDF + LogReg ===")
    print(report)
    print(f"Macro-F1: {macro_f1:.4f}")

    # ── Append to results CSV ──────────────────────────────────
    Path(results_path).parent.mkdir(parents=True, exist_ok=True)
    file_exists = Path(results_path).exists()
    with open(results_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Model", "Macro-F1", "Notes"])
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "Model": "TF-IDF + LogReg",
            "Macro-F1": f"{macro_f1:.4f}",
            "Notes": f"max_features={max_features}, ngram={ngram_range}, C={C}",
        })

    return macro_f1


# ──────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="TF-IDF + LogReg baseline")
    parser.add_argument("--train", default="data/processed/train.csv")
    parser.add_argument("--test", default="data/processed/test.csv")
    parser.add_argument("--results", default="results/baseline_comparison.csv")
    args = parser.parse_args()

    score = run_tfidf_logreg(
        train_path=args.train,
        test_path=args.test,
        results_path=args.results,
    )
    print(f"\nFinal macro-F1: {score:.4f}")
