"""Phase 5 verification suite: holdout metrics, subtype recall, SHAP, and plots."""

import json

from src.config import ARTIFACTS_DIR


def test_final_report_and_plots_exist() -> None:
    """Verify final_test_report.json and all 4 300-dpi PNG plots exist and exceed 10 KB."""
    report_path = ARTIFACTS_DIR / "reports" / "final_test_report.json"
    assert report_path.exists()
    assert report_path.stat().st_size > 0

    plot_names = [
        "model_comparison.png",
        "confusion_matrices.png",
        "pr_and_roc_curves.png",
        "shap_summary.png",
    ]
    for name in plot_names:
        plot_path = ARTIFACTS_DIR / "plots" / name
        assert plot_path.exists(), f"Missing plot: {plot_path}"
        assert plot_path.stat().st_size > 10_000, f"Plot too small: {plot_path}"


def test_holdout_ensemble_performance_and_coupled_recall() -> None:
    """Verify holdout F1 >= 0.86, PR-AUC >= 0.90, and coupled physics recall >= 0.90."""
    report_path = ARTIFACTS_DIR / "reports" / "final_test_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    ens_f1_row = next(
        row
        for row in report["holdout_metrics"]
        if row["model"] == "Calibrated_Physics_Ensemble (tau_f1)"
    )
    assert ens_f1_row["f1"] >= 0.86
    assert ens_f1_row["pr_auc"] >= 0.90

    coupled_recall = report["subtype_breakdown"]["at_tau_f1"]["coupled_physics_hdf_pwf_osf"]["recall"]
    assert coupled_recall >= 0.90


def test_shap_importance_sums_to_100_percent() -> None:
    """Verify normalized SHAP feature percentages across 12 features sum to 100.0% (+/- 0.1%)."""
    report_path = ARTIFACTS_DIR / "reports" / "final_test_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    shap_items = report["shap_feature_importance"]
    assert len(shap_items) == 12
    total_pct = sum(item["importance_pct"] for item in shap_items)
    assert abs(total_pct - 100.0) <= 0.1
