"""Phase 4 verification suite: Optuna tuning, calibration, and threshold selection."""

import json

import joblib
import numpy as np

from src.config import ARTIFACTS_DIR
from src.data_loader import get_stratified_splits

EXPECTED_ARTIFACT_KEYS = [
    "pipeline",
    "transformer",
    "best_xgb_fitted",
    "best_rf_fitted",
    "best_lgbm_fitted",
    "best_params",
    "tau_f1",
    "tau_f2",
    "oof_metrics",
    "threshold_sweep_df",
    "feature_names",
]


def test_phase_4_artifacts_exist_and_load() -> None:
    """Verify joblib model bundle and JSON tuning summary exist with expected schemas."""
    model_path = ARTIFACTS_DIR / "models" / "best_failure_model.joblib"
    summary_path = ARTIFACTS_DIR / "reports" / "tuning_summary.json"

    assert model_path.exists()
    assert summary_path.exists()

    artifact = joblib.load(model_path)
    for key in EXPECTED_ARTIFACT_KEYS:
        assert key in artifact, f"Missing key in artifact: {key}"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "best_params" in summary
    assert "tau_f1" in summary
    assert "tau_f2" in summary
    assert "oof_metrics" in summary


def test_threshold_ordering_and_calibrated_probabilities() -> None:
    """Verify 0.10 <= tau_f2 <= tau_f1 <= 0.90, probability bounds, and OOF PR-AUC >= 0.90."""
    model_path = ARTIFACTS_DIR / "models" / "best_failure_model.joblib"
    artifact = joblib.load(model_path)

    tau_f1 = float(artifact["tau_f1"])
    tau_f2 = float(artifact["tau_f2"])
    assert 0.10 <= tau_f2 <= tau_f1 <= 0.90

    oof_pr_auc = float(artifact["oof_metrics"]["pr_auc"])
    assert oof_pr_auc >= 0.90

    X_train, _, _, _, _, _ = get_stratified_splits()
    probs = artifact["pipeline"].predict_proba(X_train.iloc[:200])
    assert probs.shape == (200, 2)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
