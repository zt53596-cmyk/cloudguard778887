"""Load the AI4I CSV and return clean features (X) and target (y)."""
from pathlib import Path

import pandas as pd

from src.config import FEATURE_COLUMNS, LEAKAGE_COLUMNS, RAW_TARGET, RAW_TO_CLEAN


def load_dataset(csv_path):
    """Read the CSV, check it, and return (X, y).

    X only contains the 6 allowed features. Leakage columns are never copied into X.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. See data/README.md for how to get it."
        )

    raw = pd.read_csv(path)

    needed = list(RAW_TO_CLEAN) + [RAW_TARGET]
    missing = [col for col in needed if col not in raw.columns]
    if missing:
        raise ValueError(f"CSV is missing expected columns: {missing}")

    table = raw.rename(columns=RAW_TO_CLEAN)
    X = table[FEATURE_COLUMNS].copy()
    y = table[RAW_TARGET].astype(int)

    # Safety checks (cheap, and they catch silent mistakes early).
    leaked = [col for col in LEAKAGE_COLUMNS if col in X.columns]
    if leaked:
        raise ValueError(f"Leakage columns found in features: {leaked}")
    if X.isna().any().any() or y.isna().any():
        raise ValueError("Dataset contains missing values; this project does not expect any.")
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    return X, y
