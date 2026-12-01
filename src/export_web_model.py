"""Phase 6: Export tuned XGBoost trees, Platt calibration bridge, and reports for web."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.config import ARTIFACTS_DIR, DOCS_DIR, RANDOM_STATE
from src.data_loader import get_stratified_splits
from src.train import FeatureNameSanitizer


def _export_xgb_trees(
    xgb_model: Any,
    feature_names: list[str],
) -> list[list[dict[str, Any]]]:
    """Convert XGBClassifier booster into normalized list of node/leaf dicts."""
    feat_to_idx = {name: i for i, name in enumerate(feature_names)}
    df = xgb_model.get_booster().trees_to_dataframe()

    trees: list[list[dict[str, Any]]] = []
    for _, tree_df in df.groupby("Tree", sort=True):
        tree_df = tree_df.sort_values("Node").reset_index(drop=True)
        nodes: list[dict[str, Any]] = []
        for _, row in tree_df.iterrows():
            feat = str(row["Feature"])
            if feat == "Leaf":
                nodes.append({"v": round(float(row["Gain"]), 6)})
            else:
                yes_idx = int(str(row["Yes"]).split("-")[1])
                no_idx = int(str(row["No"]).split("-")[1])
                nodes.append(
                    {
                        "f": feat_to_idx[feat],
                        "t": round(float(row["Split"]), 6),
                        "y": yes_idx,
                        "n": no_idx,
                    }
                )
        trees.append(nodes)
    return trees


def traverse_tree(tree: list[dict[str, Any]], x: np.ndarray) -> float:
    """Evaluate a single normalized JSON decision tree on a 1D feature vector."""
    idx = 0
    while True:
        node = tree[idx]
        if "v" in node:
            return float(node["v"])
        idx = node["y"] if x[node["f"]] < node["t"] else node["n"]


def predict_js_mirror(
    trees: list[list[dict[str, Any]]],
    cal_a: float,
    cal_b: float,
    X_feat: np.ndarray,
) -> np.ndarray:
    """Python mirror of the JavaScript tree traversal + Platt calibration."""
    probs = np.zeros(len(X_feat), dtype=float)
    for i, row in enumerate(X_feat):
        tree_sum = sum(traverse_tree(tree, row) for tree in trees)
        logit = cal_a * tree_sum + cal_b
        probs[i] = 1.0 / (1.0 + np.exp(-np.clip(logit, -50.0, 50.0)))
    return probs


def _select_stratified_holdout_samples(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    subtypes_test: pd.DataFrame,
    n_samples: int = 25,
) -> list[dict[str, Any]]:
    """Select 25 representative holdout samples covering Normal, HDF, PWF, OSF, TWF."""
    rng = np.random.default_rng(RANDOM_STATE)

    def _subtype_label(row_idx: int) -> str:
        st = subtypes_test.loc[row_idx]
        for col in ["HDF", "PWF", "OSF", "TWF"]:
            if int(st[col]) == 1:
                return col
        if int(y_test.loc[row_idx]) == 1:
            return "Other"
        return "Normal"

    labels = pd.Series(
        [_subtype_label(idx) for idx in X_test.index], index=X_test.index
    )

    selected_indices: list[int] = []
    quotas = [("HDF", 4), ("PWF", 4), ("OSF", 4), ("TWF", 3), ("Normal", 10)]
    for label, count in quotas:
        pool = labels[labels == label].index.to_numpy()
        take = min(count, len(pool))
        chosen = rng.choice(pool, size=take, replace=False).tolist()
        selected_indices.extend(chosen)

    if len(selected_indices) < n_samples:
        remaining = [idx for idx in X_test.index if idx not in set(selected_indices)]
        extra = rng.choice(
            remaining, size=n_samples - len(selected_indices), replace=False
        ).tolist()
        selected_indices.extend(extra)

    samples: list[dict[str, Any]] = []
    for i, idx in enumerate(selected_indices[:n_samples], start=1):
        row = X_test.loc[idx]
        samples.append(
            {
                "sample_id": f"TEST-{i:02d}",
                "true_label": int(y_test.loc[idx]),
                "true_subtype": str(labels.loc[idx]),
                "Type": str(row["Type"]),
                "Air temperature [K]": float(row["Air temperature [K]"]),
                "Process temperature [K]": float(row["Process temperature [K]"]),
                "Rotational speed [rpm]": float(row["Rotational speed [rpm]"]),
                "Torque [Nm]": float(row["Torque [Nm]"]),
                "Tool wear [min]": float(row["Tool wear [min]"]),
            }
        )
    return samples


def export_web_artifacts(
    model_path: Path | str | None = None,
    report_path: Path | str | None = None,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Export normalized trees, Platt calibration, stats, report, and 25 samples."""
    X_train, X_test, y_train, y_test, _, subtypes_test = get_stratified_splits()

    resolved_model_path = (
        Path(model_path)
        if model_path
        else ARTIFACTS_DIR / "models" / "best_failure_model.joblib"
    )
    artifact = joblib.load(resolved_model_path)

    resolved_report_path = (
        Path(report_path)
        if report_path
        else ARTIFACTS_DIR / "reports" / "final_test_report.json"
    )
    final_report = json.loads(resolved_report_path.read_text(encoding="utf-8"))

    pipeline = artifact["pipeline"]
    transformer = artifact["transformer"]
    best_xgb_fitted = artifact["best_xgb_fitted"]
    feature_names: list[str] = list(artifact["feature_names"])

    trees = _export_xgb_trees(best_xgb_fitted, feature_names)

    # Fit 2-parameter Platt calibration bridge on X_train
    sanitizer = FeatureNameSanitizer()
    X_train_feat = sanitizer.transform(transformer.transform(X_train))
    X_train_arr = X_train_feat[feature_names].to_numpy(dtype=float)

    tree_sums = np.array(
        [sum(traverse_tree(t, row) for t in trees) for row in X_train_arr], dtype=float
    )
    ens_train_probs = pipeline.predict_proba(X_train)[:, 1]

    # Soft-label logistic regression with class-balanced weights minimizing
    # cross-entropy to ensemble probabilities
    pos_mask = ens_train_probs >= 0.5
    n_pos = max(int(pos_mask.sum()), 1)
    n_neg = max(int((~pos_mask).sum()), 1)
    bal = np.where(
        pos_mask,
        len(ens_train_probs) / (2.0 * n_pos),
        len(ens_train_probs) / (2.0 * n_neg),
    )

    X_dup = np.concatenate([tree_sums, tree_sums]).reshape(-1, 1)
    y_dup = np.concatenate([np.ones(len(tree_sums)), np.zeros(len(tree_sums))])
    w_dup = np.concatenate([ens_train_probs * bal, (1.0 - ens_train_probs) * bal])

    platt = LogisticRegression(C=1e6, max_iter=1000)
    platt.fit(X_dup, y_dup, sample_weight=w_dup)
    cal_a = float(platt.coef_[0][0])
    cal_b = float(platt.intercept_[0])

    # Feature statistics for UI sliders and local deviation attributions
    units_map = {
        "Type_Encoded": "grade (0=L, 1=M, 2=H)",
        "Air temperature K": "K",
        "Process temperature K": "K",
        "Rotational speed rpm": "rpm",
        "Torque Nm": "Nm",
        "Tool wear min": "min",
        "Temp_Diff_K": "K",
        "Power_W": "W",
        "Overstrain_Index": "Nm·min",
        "Strain_Ratio": "ratio",
        "Heat_Speed_Ratio": "K/rpm",
        "High_Wear_Zone": "flag",
    }
    feature_stats: dict[str, dict[str, Any]] = {}
    for col in feature_names:
        s = X_train_feat[col]
        feature_stats[col] = {
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
            "median": round(float(s.median()), 4),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4) if float(s.std()) > 0 else 1.0,
            "unit": units_map.get(col, ""),
        }

    holdout_samples = _select_stratified_holdout_samples(
        X_test, y_test, subtypes_test, n_samples=25
    )

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "model_info": {
            "base_tree_model": "XGBClassifier (Optuna-tuned, exported for serverless JS)",
            "calibration_target": "Calibrated_Physics_Ensemble (RF:2 + XGB:1 + LGBM:1, Sigmoid)",
            "n_trees": len(trees),
            "cal_a": round(cal_a, 8),
            "cal_b": round(cal_b, 8),
        },
        "feature_names": feature_names,
        "feature_stats": feature_stats,
        "tau_f1": float(artifact["tau_f1"]),
        "tau_f2": float(artifact["tau_f2"]),
        "trees": trees,
        "final_test_report": final_report,
        "holdout_samples": holdout_samples,
    }

    resolved_out = (
        Path(output_path) if output_path else DOCS_DIR / "model_artifacts.json"
    )
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    resolved_out.write_text(
        json.dumps(payload, separators=(",", ":")), encoding="utf-8"
    )

    size_kb = resolved_out.stat().st_size / 1024.0
    print(f"Exported {len(trees)} trees (cal_a={cal_a:.4f}, cal_b={cal_b:.4f}) to {resolved_out} ({size_kb:.1f} KB)")
    return payload


if __name__ == "__main__":
    export_web_artifacts()
