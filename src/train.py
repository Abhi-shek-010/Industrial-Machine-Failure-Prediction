"""Phase 3: Multi-model baseline benchmarking and imbalance ablation via 5-fold CV."""

from pathlib import Path
from typing import Any, Callable
import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import ARTIFACTS_DIR, CV_FOLDS, RANDOM_STATE
from src.data_loader import get_stratified_splits
from src.features import PhysicsFeatureEngineer

try:
    from catboost import CatBoostClassifier

    HAS_CATBOOST = True
except ImportError:
    CatBoostClassifier = None
    HAS_CATBOOST = False

METRIC_COLS: list[str] = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "f2",
    "pr_auc",
    "roc_auc",
    "mcc",
]


def evaluate_oof_predictions(
    y_true: pd.Series | np.ndarray,
    y_prob: pd.Series | np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Compute binary classification metrics from out-of-fold probabilities."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred_arr = (y_prob_arr >= threshold).astype(int)

    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "f2": float(fbeta_score(y_true_arr, y_pred_arr, beta=2, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true_arr, y_prob_arr)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob_arr)),
        "mcc": float(matthews_corrcoef(y_true_arr, y_pred_arr)),
    }


class FeatureNameSanitizer(BaseEstimator, TransformerMixin):
    """Strip '[', ']', and '<' from DataFrame column names for XGBoost/LightGBM."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FeatureNameSanitizer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.rename(
                columns=lambda c: str(c).replace("[", "").replace("]", "").replace("<", "")
            )
        return X


def _build_model_registry() -> list[tuple[str, str, Callable[[pd.Series], BaseEstimator]]]:
    """Return ordered list of (model_name, track, fold_estimator_factory)."""
    registry: list[tuple[str, str, Callable[[pd.Series], BaseEstimator]]] = [
        (
            "LogReg_Raw",
            "Track A (Raw)",
            lambda _y: Pipeline(
                [
                    ("physics", PhysicsFeatureEngineer(use_physics=False)),
                    ("scaler", RobustScaler()),
                    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        (
            "SVM_RBF_Raw",
            "Track A (Raw)",
            lambda _y: Pipeline(
                [
                    ("physics", PhysicsFeatureEngineer(use_physics=False)),
                    ("scaler", RobustScaler()),
                    ("clf", SVC(probability=True, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        (
            "RF_Raw",
            "Track A (Raw)",
            lambda _y: Pipeline(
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
        ),
        (
            "XGB_Raw",
            "Track A (Raw)",
            lambda _y: Pipeline(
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
        ),
        (
            "RF_Physics",
            "Track B (Physics)",
            lambda _y: Pipeline(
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
        ),
        (
            "XGB_Physics",
            "Track B (Physics)",
            lambda _y: Pipeline(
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
        ),
        (
            "LGBM_Physics",
            "Track B (Physics)",
            lambda _y: Pipeline(
                [
                    ("physics", PhysicsFeatureEngineer(use_physics=True)),
                    ("sanitize", FeatureNameSanitizer()),
                    (
                        "clf",
                        LGBMClassifier(
                            random_state=RANDOM_STATE, verbose=-1, n_jobs=-1
                        ),
                    ),
                ]
            ),
        ),
    ]

    if HAS_CATBOOST and CatBoostClassifier is not None:
        registry.append(
            (
                "CatBoost_Physics",
                "Track B (Physics)",
                lambda _y: Pipeline(
                    [
                        ("physics", PhysicsFeatureEngineer(use_physics=True)),
                        (
                            "clf",
                            CatBoostClassifier(random_seed=RANDOM_STATE, verbose=0),
                        ),
                    ]
                ),
            )
        )
    else:
        warnings.warn(
            "catboost is not installed in the current environment; skipping CatBoost_Physics.",
            RuntimeWarning,
            stacklevel=2,
        )

    registry.extend(
        [
            (
                "XGB_Physics_Weighted",
                "Track C (Imbalance)",
                lambda y_fold: Pipeline(
                    [
                        ("physics", PhysicsFeatureEngineer(use_physics=True)),
                        ("sanitize", FeatureNameSanitizer()),
                        (
                            "clf",
                            XGBClassifier(
                                random_state=RANDOM_STATE,
                                eval_metric="logloss",
                                n_jobs=-1,
                                scale_pos_weight=float(
                                    (y_fold == 0).sum() / max((y_fold == 1).sum(), 1)
                                ),
                            ),
                        ),
                    ]
                ),
            ),
            (
                "XGB_Physics_SMOTENC",
                "Track C (Imbalance)",
                lambda _y: ImbPipeline(
                    [
                        ("physics", PhysicsFeatureEngineer(use_physics=True)),
                        ("sanitize", FeatureNameSanitizer()),
                        (
                            "smote",
                            SMOTENC(
                                categorical_features=[0, 11],
                                random_state=RANDOM_STATE,
                            ),
                        ),
                        (
                            "clf",
                            XGBClassifier(
                                random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1
                            ),
                        ),
                    ]
                ),
            ),
        ]
    )
    return registry


def _format_markdown_table(df: pd.DataFrame) -> str:
    """Format benchmark DataFrame as a GitHub-flavored Markdown table."""
    cols = ["model", "track"] + METRIC_COLS
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---", "---"] + ["---:"] * len(METRIC_COLS)) + " |"
    rows = []
    for _, row in df[cols].iterrows():
        vals = [str(row["model"]), str(row["track"])] + [
            f"{float(row[c]):.4f}" for c in METRIC_COLS
        ]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows])


def run_benchmark(
    output_path: Path | str | None = None,
) -> pd.DataFrame:
    """Run 5-fold stratified OOF CV on X_train ONLY and save sorted benchmark CSV."""
    X_train, _, y_train, _, _, _ = get_stratified_splits()

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    registry = _build_model_registry()

    results: list[dict[str, Any]] = []
    for model_name, track, estimator_factory in registry:
        oof_probs = np.zeros(len(X_train), dtype=float)
        for train_idx, val_idx in skf.split(X_train, y_train):
            X_fold_train = X_train.iloc[train_idx]
            y_fold_train = y_train.iloc[train_idx]
            X_fold_val = X_train.iloc[val_idx]

            estimator = estimator_factory(y_fold_train)
            estimator.fit(X_fold_train, y_fold_train)
            oof_probs[val_idx] = estimator.predict_proba(X_fold_val)[:, 1]

        metrics = evaluate_oof_predictions(y_train, oof_probs, threshold=0.50)
        results.append({"model": model_name, "track": track, **metrics})

    benchmark_df = (
        pd.DataFrame(results)
        .sort_values(by="pr_auc", ascending=False)
        .reset_index(drop=True)
    )

    csv_path = (
        Path(output_path)
        if output_path
        else ARTIFACTS_DIR / "reports" / "cv_benchmark.csv"
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    benchmark_df.to_csv(csv_path, index=False)

    print("\n### 5-Fold Stratified OOF Cross-Validation Benchmark (Sorted by PR-AUC)\n")
    print(_format_markdown_table(benchmark_df))
    print(f"\nSaved benchmark report to: {csv_path}")

    return benchmark_df


if __name__ == "__main__":
    run_benchmark()
