"""Phase 4: Bayesian optimization (Optuna), sigmoid calibration, and threshold tuning."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import ARTIFACTS_DIR, CV_FOLDS, RANDOM_STATE
from src.data_loader import get_stratified_splits
from src.features import PhysicsFeatureEngineer
from src.train import FeatureNameSanitizer, evaluate_oof_predictions

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _compute_oof_pr_auc(
    estimator: Any,
    X_feat: pd.DataFrame,
    y_train: pd.Series,
    skf: StratifiedKFold,
) -> float:
    """Compute 5-fold out-of-fold PR-AUC on pre-transformed training features."""
    oof_probs = np.zeros(len(X_feat), dtype=float)
    for train_idx, val_idx in skf.split(X_feat, y_train):
        fold_est = clone(estimator)
        fold_est.fit(X_feat.iloc[train_idx], y_train.iloc[train_idx])
        oof_probs[val_idx] = fold_est.predict_proba(X_feat.iloc[val_idx])[:, 1]
    return float(average_precision_score(y_train, oof_probs))


def _tune_random_forest(
    X_feat: pd.DataFrame,
    y_train: pd.Series,
    skf: StratifiedKFold,
    n_trials: int,
) -> tuple[dict[str, Any], float]:
    """Run Optuna TPE study for RandomForestClassifier maximizing OOF PR-AUC."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 500),
            "max_depth": trial.suggest_int("max_depth", 6, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
            "max_features": trial.suggest_categorical(
                "max_features", ["sqrt", "log2", 0.6, 0.8]
            ),
            "class_weight": trial.suggest_categorical(
                "class_weight", [None, "balanced", "balanced_subsample"]
            ),
        }
        clf = RandomForestClassifier(**params, random_state=RANDOM_STATE, n_jobs=-1)
        return _compute_oof_pr_auc(clf, X_feat, y_train, skf)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    study.optimize(objective, n_trials=n_trials)
    return dict(study.best_params), float(study.best_value)


def _tune_xgboost(
    X_feat: pd.DataFrame,
    y_train: pd.Series,
    skf: StratifiedKFold,
    n_trials: int,
) -> tuple[dict[str, Any], float]:
    """Run Optuna TPE study for XGBClassifier maximizing OOF PR-AUC."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 150, 500),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 15.0),
        }
        clf = XGBClassifier(
            **params, random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1
        )
        return _compute_oof_pr_auc(clf, X_feat, y_train, skf)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    study.optimize(objective, n_trials=n_trials)
    return dict(study.best_params), float(study.best_value)


def _tune_lightgbm(
    X_feat: pd.DataFrame,
    y_train: pd.Series,
    skf: StratifiedKFold,
    n_trials: int,
) -> tuple[dict[str, Any], float]:
    """Run Optuna TPE study for LGBMClassifier maximizing OOF PR-AUC."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 150, 500),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 40),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 15.0),
        }
        clf = LGBMClassifier(
            **params, random_state=RANDOM_STATE, verbose=-1, n_jobs=-1
        )
        return _compute_oof_pr_auc(clf, X_feat, y_train, skf)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    study.optimize(objective, n_trials=n_trials)
    return dict(study.best_params), float(study.best_value)


def sweep_thresholds(
    y_true: pd.Series | np.ndarray,
    y_prob: pd.Series | np.ndarray,
) -> tuple[float, float, pd.DataFrame]:
    """Sweep thresholds [0.10, 0.90] to find tau_f1 and tau_f2."""
    thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
    rows = []
    for tau in thresholds:
        metrics = evaluate_oof_predictions(y_true, y_prob, threshold=float(tau))
        rows.append({"threshold": float(tau), **metrics})

    sweep_df = pd.DataFrame(rows)
    tau_f1 = float(sweep_df.loc[sweep_df["f1"].idxmax(), "threshold"])
    tau_f2 = float(sweep_df.loc[sweep_df["f2"].idxmax(), "threshold"])
    return tau_f1, tau_f2, sweep_df


def run_tuning(
    n_trials: int = 40,
    model_path: Path | str | None = None,
    summary_path: Path | str | None = None,
) -> dict[str, Any]:
    """Execute Optuna tuning, ensemble calibration, threshold sweep, and persistence."""
    X_train, _, y_train, _, _, _ = get_stratified_splits()
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    transformer = PhysicsFeatureEngineer(use_physics=True)
    sanitizer = FeatureNameSanitizer()
    X_train_phys = transformer.fit_transform(X_train)
    X_train_feat = sanitizer.fit_transform(X_train_phys)
    feature_names = list(X_train_feat.columns)

    print("Running Optuna study for RandomForestClassifier (40 trials)...")
    rf_params, rf_cv_pr_auc = _tune_random_forest(X_train_feat, y_train, skf, n_trials)
    print(f"  Best RF OOF PR-AUC: {rf_cv_pr_auc:.4f}")

    print("Running Optuna study for XGBClassifier (40 trials)...")
    xgb_params, xgb_cv_pr_auc = _tune_xgboost(X_train_feat, y_train, skf, n_trials)
    print(f"  Best XGB OOF PR-AUC: {xgb_cv_pr_auc:.4f}")

    print("Running Optuna study for LGBMClassifier (40 trials)...")
    lgbm_params, lgbm_cv_pr_auc = _tune_lightgbm(X_train_feat, y_train, skf, n_trials)
    print(f"  Best LGBM OOF PR-AUC: {lgbm_cv_pr_auc:.4f}")

    best_rf = RandomForestClassifier(**rf_params, random_state=RANDOM_STATE, n_jobs=-1)
    best_xgb = XGBClassifier(
        **xgb_params, random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1
    )
    best_lgbm = LGBMClassifier(
        **lgbm_params, random_state=RANDOM_STATE, verbose=-1, n_jobs=-1
    )

    ensemble = VotingClassifier(
        estimators=[
            ("rf", clone(best_rf)),
            ("xgb", clone(best_xgb)),
            ("lgbm", clone(best_lgbm)),
        ],
        voting="soft",
        weights=[2, 1, 1],
    )
    calibrated_ensemble = CalibratedClassifierCV(
        estimator=ensemble, method="sigmoid", cv=CV_FOLDS
    )

    print("Computing 5-fold OOF calibrated probabilities for VotingClassifier...")
    oof_probs = cross_val_predict(
        calibrated_ensemble,
        X_train_feat,
        y_train,
        cv=skf,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    tau_f1, tau_f2, threshold_sweep_df = sweep_thresholds(y_train, oof_probs)
    oof_metrics = {
        "pr_auc": float(average_precision_score(y_train, oof_probs)),
        "at_tau_f1": evaluate_oof_predictions(y_train, oof_probs, threshold=tau_f1),
        "at_tau_f2": evaluate_oof_predictions(y_train, oof_probs, threshold=tau_f2),
        "at_default_0_50": evaluate_oof_predictions(y_train, oof_probs, threshold=0.50),
    }

    print(
        f"Calibrated Ensemble OOF PR-AUC: {oof_metrics['pr_auc']:.4f} | "
        f"tau_f1={tau_f1:.2f} (F1={oof_metrics['at_tau_f1']['f1']:.4f}) | "
        f"tau_f2={tau_f2:.2f} (F2={oof_metrics['at_tau_f2']['f2']:.4f})"
    )

    # Fit final pipeline and standalone models on full X_train
    final_pipeline = Pipeline(
        [
            ("physics", PhysicsFeatureEngineer(use_physics=True)),
            ("sanitize", FeatureNameSanitizer()),
            ("clf", clone(calibrated_ensemble)),
        ]
    )
    final_pipeline.fit(X_train, y_train)

    best_rf_fitted = clone(best_rf).fit(X_train_feat, y_train)
    best_xgb_fitted = clone(best_xgb).fit(X_train_feat, y_train)
    best_lgbm_fitted = clone(best_lgbm).fit(X_train_feat, y_train)

    best_params = {
        "rf": {"params": rf_params, "oof_pr_auc": rf_cv_pr_auc},
        "xgb": {"params": xgb_params, "oof_pr_auc": xgb_cv_pr_auc},
        "lgbm": {"params": lgbm_params, "oof_pr_auc": lgbm_cv_pr_auc},
    }

    artifact: dict[str, Any] = {
        "pipeline": final_pipeline,
        "transformer": transformer,
        "best_xgb_fitted": best_xgb_fitted,
        "best_rf_fitted": best_rf_fitted,
        "best_lgbm_fitted": best_lgbm_fitted,
        "best_params": best_params,
        "tau_f1": tau_f1,
        "tau_f2": tau_f2,
        "oof_metrics": oof_metrics,
        "threshold_sweep_df": threshold_sweep_df,
        "feature_names": feature_names,
    }

    resolved_model_path = (
        Path(model_path)
        if model_path
        else ARTIFACTS_DIR / "models" / "best_failure_model.joblib"
    )
    resolved_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, resolved_model_path)

    resolved_summary_path = (
        Path(summary_path)
        if summary_path
        else ARTIFACTS_DIR / "reports" / "tuning_summary.json"
    )
    resolved_summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "n_trials_per_model": n_trials,
        "ensemble_weights": [2, 1, 1],
        "calibration_method": "sigmoid",
        "best_params": best_params,
        "tau_f1": tau_f1,
        "tau_f2": tau_f2,
        "oof_metrics": oof_metrics,
    }
    resolved_summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(f"Saved model artifact to: {resolved_model_path}")
    print(f"Saved tuning summary to: {resolved_summary_path}")
    return artifact


if __name__ == "__main__":
    run_tuning()
