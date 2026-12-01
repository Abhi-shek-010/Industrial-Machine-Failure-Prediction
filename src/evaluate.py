"""Phase 5: Holdout evaluation, subtype recall breakdown, SHAP, and publication charts."""

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from src.config import ARTIFACTS_DIR, LEAK_COLS, RANDOM_STATE, WEAR_ADVISORY_MIN
from src.data_loader import get_stratified_splits
from src.features import PhysicsFeatureEngineer
from src.train import FeatureNameSanitizer, evaluate_oof_predictions


def _downsample_curve(x: np.ndarray, y: np.ndarray, n_points: int = 100) -> dict[str, list[float]]:
    """Downsample 1D curve coordinates to `n_points` evenly spaced indices for JSON."""
    if len(x) <= n_points:
        return {"x": [float(v) for v in x], "y": [float(v) for v in y]}
    idx = np.linspace(0, len(x) - 1, n_points, dtype=int)
    return {"x": [float(v) for v in x[idx]], "y": [float(v) for v in y[idx]]}


def _compute_subtype_breakdown(
    y_pred: np.ndarray,
    X_test: pd.DataFrame,
    subtypes_test: pd.DataFrame,
) -> dict[str, Any]:
    """Compute per-subtype detection counts and TWF + wear-advisory incremental recall."""
    breakdown: dict[str, Any] = {}
    for col in LEAK_COLS:
        mask = subtypes_test[col].to_numpy() == 1
        total = int(mask.sum())
        caught = int((mask & (y_pred == 1)).sum())
        breakdown[col] = {
            "caught": caught,
            "total": total,
            "recall": float(caught / total) if total > 0 else 0.0,
        }

    coupled_mask = (
        (subtypes_test["HDF"].to_numpy() == 1)
        | (subtypes_test["PWF"].to_numpy() == 1)
        | (subtypes_test["OSF"].to_numpy() == 1)
    )
    coupled_total = int(coupled_mask.sum())
    coupled_caught = int((coupled_mask & (y_pred == 1)).sum())

    twf_mask = subtypes_test["TWF"].to_numpy() == 1
    twf_total = int(twf_mask.sum())
    twf_ml_caught = int((twf_mask & (y_pred == 1)).sum())
    wear_advisory = X_test["Tool wear [min]"].to_numpy() >= WEAR_ADVISORY_MIN
    twf_aug_caught = int((twf_mask & ((y_pred == 1) | wear_advisory)).sum())

    return {
        "per_subtype": breakdown,
        "coupled_physics_hdf_pwf_osf": {
            "caught": coupled_caught,
            "total": coupled_total,
            "recall": float(coupled_caught / coupled_total) if coupled_total > 0 else 0.0,
        },
        "twf_advisory_augmentation": {
            "wear_threshold_min": WEAR_ADVISORY_MIN,
            "total_twf": twf_total,
            "ml_only_caught": twf_ml_caught,
            "ml_only_recall": float(twf_ml_caught / twf_total) if twf_total > 0 else 0.0,
            "rule_augmented_caught": twf_aug_caught,
            "rule_augmented_recall": float(twf_aug_caught / twf_total) if twf_total > 0 else 0.0,
            "incremental_twf_caught": twf_aug_caught - twf_ml_caught,
            "incremental_twf_recall_gain": (
                float((twf_aug_caught - twf_ml_caught) / twf_total) if twf_total > 0 else 0.0
            ),
        },
    }


def _plot_model_comparison(metrics_table: list[dict[str, Any]], out_path: Path) -> None:
    """Save grouped bar chart comparing Precision, Recall, F1, and PR-AUC."""
    df = pd.DataFrame(metrics_table)
    metrics_to_plot = ["precision", "recall", "f1", "pr_auc"]
    labels = ["Precision", "Recall", "F1-Score", "PR-AUC"]
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]

    x = np.arange(len(df))
    width = 0.19

    fig, ax = plt.subplots(figsize=(13, 5.8), dpi=300)
    for i, (col, label, color) in enumerate(zip(metrics_to_plot, labels, colors)):
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, df[col], width, label=label, color=color, alpha=0.92)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Holdout Test Set (n = 2,000): Baseline vs. Tuned Physics Ensemble")
    ax.legend(loc="upper left", ncol=4, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrices(
    y_test: pd.Series,
    xgb_raw_pred: np.ndarray,
    ens_f1_pred: np.ndarray,
    tau_f1: float,
    out_path: Path,
) -> None:
    """Save side-by-side confusion matrices highlighting False Negative reduction."""
    cm_raw = confusion_matrix(y_test, xgb_raw_pred)
    cm_ens = confusion_matrix(y_test, ens_f1_pred)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    configs = [
        (axes[0], cm_raw, "XGB_Raw (τ = 0.50)", "Blues"),
        (axes[1], cm_ens, f"Calibrated_Physics_Ensemble (τ_F1 = {tau_f1:.2f})", "Greens"),
    ]
    tick_labels = ["Normal (0)", "Failure (1)"]

    for ax, cm, title, cmap in configs:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            cbar=False,
            xticklabels=tick_labels,
            yticklabels=tick_labels,
            annot_kws={"size": 12, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    fn_raw = int(cm_raw[1, 0])
    fn_ens = int(cm_ens[1, 0])
    fig.suptitle(
        f"Holdout Confusion Matrices — False Negatives Reduced: {fn_raw} → {fn_ens}",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_pr_and_roc_curves(
    y_test: pd.Series,
    curves_data: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Save two-panel Precision-Recall and ROC curve comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=300)
    styles = {
        "XGB_Raw": ("#4C78A8", "--"),
        "RF_Physics_Default": ("#F58518", "-."),
        "Calibrated_Physics_Ensemble": ("#E45756", "-"),
    }

    # Panel 1: Precision-Recall
    ax_pr = axes[0]
    for name, (color, ls) in styles.items():
        d = curves_data[name]
        ax_pr.plot(
            d["pr_curve_full_recall"],
            d["pr_curve_full_precision"],
            color=color,
            linestyle=ls,
            linewidth=2.0,
            label=f"{name} (PR-AUC = {d['pr_auc']:.4f})",
        )
    baseline_rate = float(np.mean(y_test))
    ax_pr.axhline(baseline_rate, color="#777777", linestyle=":", linewidth=1.2, label=f"No-Skill ({baseline_rate:.4f})")
    ax_pr.set_title("Precision-Recall Curve (Holdout Test Set)")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_xlim(0.0, 1.02)
    ax_pr.set_ylim(0.0, 1.05)
    ax_pr.legend(loc="lower left", fontsize=8.5)
    ax_pr.grid(alpha=0.3)

    # Panel 2: ROC
    ax_roc = axes[1]
    for name, (color, ls) in styles.items():
        d = curves_data[name]
        ax_roc.plot(
            d["roc_curve_full_fpr"],
            d["roc_curve_full_tpr"],
            color=color,
            linestyle=ls,
            linewidth=2.0,
            label=f"{name} (ROC-AUC = {d['roc_auc']:.4f})",
        )
    ax_roc.plot([0, 1], [0, 1], color="#777777", linestyle=":", linewidth=1.2, label="Random (0.5000)")
    ax_roc.set_title("ROC Curve (Holdout Test Set)")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_xlim(0.0, 1.02)
    ax_roc.set_ylim(0.0, 1.05)
    ax_roc.legend(loc="lower right", fontsize=8.5)
    ax_roc.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_shap_summary(
    shap_vals: np.ndarray,
    X_test_feat: pd.DataFrame,
    shap_shares_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Save 2-panel SHAP importance bar chart (%) and beeswarm summary plot."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.0), dpi=300)

    # Panel 1: Horizontal bar of normalized % shares
    ordered = shap_shares_df.sort_values("importance_pct", ascending=True)
    axes[0].barh(ordered["feature"], ordered["importance_pct"], color="#4C78A8", alpha=0.9)
    for i, val in enumerate(ordered["importance_pct"]):
        axes[0].text(val + 0.4, i, f"{val:.2f}%", va="center", fontsize=8.5)
    axes[0].set_xlim(0, float(ordered["importance_pct"].max()) * 1.18)
    axes[0].set_xlabel("Normalized Mean |SHAP| Share (%)")
    axes[0].set_title("Global SHAP Feature Attribution Share")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    # Panel 2: SHAP Beeswarm
    plt.sca(axes[1])
    shap.summary_plot(
        shap_vals,
        X_test_feat,
        plot_type="dot",
        show=False,
        max_display=len(X_test_feat.columns),
        plot_size=None,
    )
    axes[1].set_title("SHAP Value Impact on Failure Log-Odds")

    fig.suptitle(
        "Holdout Explainability: TreeExplainer on Tuned XGBoost (n = 2,000)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_evaluation(
    model_path: Path | str | None = None,
    report_path: Path | str | None = None,
    plots_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run full Phase 5 holdout evaluation, SHAP attribution, and chart generation."""
    X_train, X_test, y_train, y_test, _, subtypes_test = get_stratified_splits()

    resolved_model_path = (
        Path(model_path)
        if model_path
        else ARTIFACTS_DIR / "models" / "best_failure_model.joblib"
    )
    artifact = joblib.load(resolved_model_path)

    pipeline = artifact["pipeline"]
    transformer = artifact["transformer"]
    best_xgb_fitted = artifact["best_xgb_fitted"]
    tau_f1 = float(artifact["tau_f1"])
    tau_f2 = float(artifact["tau_f2"])

    # Fit clean reference baselines on X_train
    reference_models: dict[str, Pipeline] = {
        "LogReg_Raw": Pipeline(
            [
                ("physics", PhysicsFeatureEngineer(use_physics=False)),
                ("scaler", RobustScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "RF_Raw": Pipeline(
            [
                ("physics", PhysicsFeatureEngineer(use_physics=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
                    ),
                ),
            ]
        ),
        "XGB_Raw": Pipeline(
            [
                ("physics", PhysicsFeatureEngineer(use_physics=False)),
                ("sanitize", FeatureNameSanitizer()),
                (
                    "clf",
                    XGBClassifier(
                        random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1
                    ),
                ),
            ]
        ),
        "RF_Physics_Default": Pipeline(
            [
                ("physics", PhysicsFeatureEngineer(use_physics=True)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
                    ),
                ),
            ]
        ),
        "XGB_Physics_Default": Pipeline(
            [
                ("physics", PhysicsFeatureEngineer(use_physics=True)),
                ("sanitize", FeatureNameSanitizer()),
                (
                    "clf",
                    XGBClassifier(
                        random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1
                    ),
                ),
            ]
        ),
    }

    holdout_probs: dict[str, np.ndarray] = {}
    metrics_table: list[dict[str, Any]] = []
    confusion_matrices: dict[str, dict[str, int]] = {}

    for name, est in reference_models.items():
        est.fit(X_train, y_train)
        probs = est.predict_proba(X_test)[:, 1]
        holdout_probs[name] = probs
        m = evaluate_oof_predictions(y_test, probs, threshold=0.50)
        cm = confusion_matrix(y_test, (probs >= 0.50).astype(int))
        confusion_matrices[name] = {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        }
        metrics_table.append({"model": name, "threshold": 0.50, **m})

    ens_probs = pipeline.predict_proba(X_test)[:, 1]
    holdout_probs["Calibrated_Physics_Ensemble"] = ens_probs

    for label, tau in [
        ("Calibrated_Physics_Ensemble (tau_f1)", tau_f1),
        ("Calibrated_Physics_Ensemble (tau_f2)", tau_f2),
    ]:
        m = evaluate_oof_predictions(y_test, ens_probs, threshold=tau)
        cm = confusion_matrix(y_test, (ens_probs >= tau).astype(int))
        confusion_matrices[label] = {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        }
        metrics_table.append({"model": label, "threshold": tau, **m})

    # Per-subtype detection breakdown
    ens_pred_f1 = (ens_probs >= tau_f1).astype(int)
    ens_pred_f2 = (ens_probs >= tau_f2).astype(int)
    subtype_breakdown = {
        "at_tau_f1": _compute_subtype_breakdown(ens_pred_f1, X_test, subtypes_test),
        "at_tau_f2": _compute_subtype_breakdown(ens_pred_f2, X_test, subtypes_test),
    }

    # SHAP explainability on transformed X_test
    sanitizer = FeatureNameSanitizer()
    X_test_feat = sanitizer.transform(transformer.transform(X_test))
    explainer = shap.TreeExplainer(best_xgb_fitted)
    raw_shap = explainer.shap_values(X_test_feat)
    if isinstance(raw_shap, list):
        shap_vals = np.asarray(raw_shap[1], dtype=float)
    else:
        shap_arr = np.asarray(raw_shap, dtype=float)
        shap_vals = shap_arr[:, :, 1] if shap_arr.ndim == 3 else shap_arr

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    total_shap = float(mean_abs_shap.sum())
    pct_shares = 100.0 * mean_abs_shap / total_shap
    shap_shares_df = (
        pd.DataFrame(
            {
                "feature": list(X_test_feat.columns),
                "mean_abs_shap": [float(v) for v in mean_abs_shap],
                "importance_pct": [float(v) for v in pct_shares],
            }
        )
        .sort_values("importance_pct", ascending=False)
        .reset_index(drop=True)
    )

    # PR & ROC curve data (full for plotting + 100-point downsampled for JSON)
    curves_plot_data: dict[str, dict[str, Any]] = {}
    curves_json_data: dict[str, dict[str, Any]] = {}
    for curve_name in ["XGB_Raw", "RF_Physics_Default", "Calibrated_Physics_Ensemble"]:
        probs = holdout_probs[curve_name]
        prec, rec, _ = precision_recall_curve(y_test, probs)
        fpr, tpr, _ = roc_curve(y_test, probs)
        pr_auc_val = float(average_precision_score(y_test, probs))
        roc_auc_val = float(roc_auc_score(y_test, probs))
        curves_plot_data[curve_name] = {
            "pr_auc": pr_auc_val,
            "roc_auc": roc_auc_val,
            "pr_curve_full_recall": rec,
            "pr_curve_full_precision": prec,
            "roc_curve_full_fpr": fpr,
            "roc_curve_full_tpr": tpr,
        }
        curves_json_data[curve_name] = {
            "pr_auc": pr_auc_val,
            "roc_auc": roc_auc_val,
            "pr_curve": _downsample_curve(rec, prec, n_points=100),
            "roc_curve": _downsample_curve(fpr, tpr, n_points=100),
        }

    # Generate 4 publication-grade plots (300 dpi)
    resolved_plots_dir = Path(plots_dir) if plots_dir else ARTIFACTS_DIR / "plots"
    resolved_plots_dir.mkdir(parents=True, exist_ok=True)

    _plot_model_comparison(
        metrics_table, resolved_plots_dir / "model_comparison.png"
    )
    _plot_confusion_matrices(
        y_test,
        (holdout_probs["XGB_Raw"] >= 0.50).astype(int),
        ens_pred_f1,
        tau_f1,
        resolved_plots_dir / "confusion_matrices.png",
    )
    _plot_pr_and_roc_curves(
        y_test,
        curves_plot_data,
        resolved_plots_dir / "pr_and_roc_curves.png",
    )
    _plot_shap_summary(
        shap_vals,
        X_test_feat,
        shap_shares_df,
        resolved_plots_dir / "shap_summary.png",
    )

    final_report: dict[str, Any] = {
        "n_test": int(len(X_test)),
        "test_positive_count": int((y_test == 1).sum()),
        "tau_f1": tau_f1,
        "tau_f2": tau_f2,
        "holdout_metrics": metrics_table,
        "confusion_matrices": confusion_matrices,
        "subtype_breakdown": subtype_breakdown,
        "curves": curves_json_data,
        "shap_feature_importance": shap_shares_df.to_dict(orient="records"),
    }

    resolved_report_path = (
        Path(report_path)
        if report_path
        else ARTIFACTS_DIR / "reports" / "final_test_report.json"
    )
    resolved_report_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_report_path.write_text(json.dumps(final_report, indent=2), encoding="utf-8")

    print(f"Saved final holdout report to: {resolved_report_path}")
    print(f"Saved 4 publication plots to: {resolved_plots_dir}")
    return final_report


if __name__ == "__main__":
    run_evaluation()
