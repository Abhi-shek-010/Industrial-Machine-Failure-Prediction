"""Phase 3 verification suite: 5-fold CV benchmark and imbalance ablation."""

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR
from src.train import HAS_CATBOOST, METRIC_COLS, evaluate_oof_predictions, run_benchmark


def test_evaluate_oof_predictions_metrics() -> None:
    """Verify all 8 metrics are returned and finite on synthetic OOF probabilities."""
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.6, 0.4, 0.9])
    metrics = evaluate_oof_predictions(y_true, y_prob, threshold=0.50)

    assert set(metrics.keys()) == set(METRIC_COLS)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["f2"] == 1.0
    assert metrics["pr_auc"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["mcc"] == 1.0


def test_run_benchmark_end_to_end() -> None:
    """Verify cv_benchmark.csv generation, schema, sorting, NaN-freedom, and physics uplift."""
    df = run_benchmark()
    csv_path = ARTIFACTS_DIR / "reports" / "cv_benchmark.csv"
    assert csv_path.exists()

    loaded = pd.read_csv(csv_path)
    expected_rows = 10 if HAS_CATBOOST else 9
    assert len(loaded) == expected_rows
    assert len(df) == expected_rows

    for col in METRIC_COLS:
        assert col in loaded.columns
        assert not loaded[col].isna().any()

    # Verify descending sort by pr_auc
    assert loaded["pr_auc"].is_monotonic_decreasing

    # Verify physics feature uplift on XGBoost
    xgb_phys = loaded.loc[loaded["model"] == "XGB_Physics"].iloc[0]
    xgb_raw = loaded.loc[loaded["model"] == "XGB_Raw"].iloc[0]
    assert xgb_phys["pr_auc"] > xgb_raw["pr_auc"]
    assert xgb_phys["f1"] > xgb_raw["f1"]
