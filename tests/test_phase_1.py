"""Phase 1 verification suite: scaffolding, data hygiene, and leakage-free splitting."""

import pytest

from src.config import ID_COLS, LEAK_COLS, RAW_FEATURES
from src.data_loader import (
    audit_label_anomalies,
    get_stratified_splits,
    load_raw_dataset,
)


def test_load_raw_dataset_schema_and_completeness() -> None:
    """Dataset must have 10,000 rows, 14 columns, and zero missing values."""
    df = load_raw_dataset()
    assert df.shape == (10000, 14)
    assert int(df.isna().sum().sum()) == 0


def test_stratified_split_shapes_and_no_leakage() -> None:
    """Splits must have exact shapes (8000, 6)/(2000, 6) with zero ID/leak columns."""
    X_train, X_test, y_train, y_test, subtypes_train, subtypes_test = get_stratified_splits()

    assert X_train.shape == (8000, 6)
    assert X_test.shape == (2000, 6)
    assert y_train.shape == (8000,)
    assert y_test.shape == (2000,)
    assert subtypes_train.shape == (8000, 5)
    assert subtypes_test.shape == (2000, 5)

    forbidden = set(ID_COLS + LEAK_COLS)
    assert forbidden.isdisjoint(set(X_train.columns))
    assert forbidden.isdisjoint(set(X_test.columns))
    assert list(X_train.columns) == RAW_FEATURES
    assert list(X_test.columns) == RAW_FEATURES


def test_stratification_accuracy() -> None:
    """Positive class rate in both train and test splits must match 0.0339 within 0.001."""
    _, _, y_train, y_test, _, _ = get_stratified_splits()
    expected_rate = 0.0339

    assert abs(float(y_train.mean()) - expected_rate) <= 0.001
    assert abs(float(y_test.mean()) - expected_rate) <= 0.001


def test_audit_label_anomalies() -> None:
    """Label audit must detect 18 RNF-only rows and 9 unexplained failures (27 total)."""
    df = load_raw_dataset()
    audit = audit_label_anomalies(df)

    assert audit["rnf_only_count"] == 18
    assert len(audit["rnf_only_indices"]) == 18
    assert audit["unexplained_failure_count"] == 9
    assert len(audit["unexplained_failure_indices"]) == 9
    assert audit["total_anomalies"] == 27

