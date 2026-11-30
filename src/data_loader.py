"""Leakage-free dataset ingestion, validation, label auditing, and splitting."""

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_PATH,
    ID_COLS,
    LEAK_COLS,
    RANDOM_STATE,
    RAW_FEATURES,
    TARGET_COL,
    TEST_SIZE,
)

EXPECTED_COLUMNS: list[str] = ID_COLS + RAW_FEATURES + [TARGET_COL] + LEAK_COLS


def load_raw_dataset(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the raw AI4I 2020 dataset and validate schema and completeness."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)

    if len(df.columns) != 14 or list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected dataset schema. Expected 14 columns {EXPECTED_COLUMNS}, "
            f"got {len(df.columns)} columns {list(df.columns)}."
        )

    missing_count = int(df.isna().sum().sum())
    if missing_count != 0:
        raise ValueError(f"Expected zero missing values, found {missing_count}.")

    return df


def audit_label_anomalies(df: pd.DataFrame) -> dict[str, Any]:
    """Audit known AI4I 2020 label anomalies without mutating the dataset.

    Identifies:
    - Rows where Random Failure (RNF == 1) occurred but Machine failure == 0.
    - Rows where Machine failure == 1 but all failure subtype flags sum to 0.
    """
    rnf_only_mask = (df["RNF"] == 1) & (df[TARGET_COL] == 0)
    unexplained_mask = (df[TARGET_COL] == 1) & (df[LEAK_COLS].sum(axis=1) == 0)

    return {
        "rnf_only_count": int(rnf_only_mask.sum()),
        "rnf_only_indices": df.index[rnf_only_mask].tolist(),
        "unexplained_failure_count": int(unexplained_mask.sum()),
        "unexplained_failure_indices": df.index[unexplained_mask].tolist(),
        "total_anomalies": int((rnf_only_mask | unexplained_mask).sum()),
    }


def get_stratified_splits(
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    path: Path | str = DATA_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    """Load data, strip identifier and leak columns, and return stratified splits.

    Retains failure subtype indicators (LEAK_COLS) in separate DataFrames for
    post-hoc error analysis only.
    """
    df = load_raw_dataset(path=path)

    X = df.drop(columns=ID_COLS + LEAK_COLS + [TARGET_COL])
    y = df[TARGET_COL].copy()
    subtypes = df[LEAK_COLS].copy()

    X_train, X_test, y_train, y_test, subtypes_train, subtypes_test = train_test_split(
        X,
        y,
        subtypes,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test, subtypes_train, subtypes_test

