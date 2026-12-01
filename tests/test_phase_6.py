"""Phase 6 verification suite: serverless JSON export, JS-vs-Python parity, and UI."""

import json

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, DOCS_DIR, RAW_FEATURES
from src.data_loader import get_stratified_splits
from src.export_web_model import predict_js_mirror
from src.train import FeatureNameSanitizer

WINDOW_IDS = [
    "win-live",
    "win-batch",
    "win-history",
    "win-performance",
    "win-physics",
]


def test_web_assets_exist_and_json_under_2mb() -> None:
    """Verify docs/ web assets exist and model_artifacts.json is valid JSON < 2 MB."""
    for fname in ["model_artifacts.json", "index.html", "styles.css", "app.js"]:
        path = DOCS_DIR / fname
        assert path.exists(), f"Missing web asset: {path}"
        assert path.stat().st_size > 0

    json_path = DOCS_DIR / "model_artifacts.json"
    assert json_path.stat().st_size < 2 * 1024 * 1024

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(payload["trees"]) == payload["model_info"]["n_trees"]
    assert len(payload["holdout_samples"]) == 25
    assert len(payload["feature_names"]) == 12


def test_js_mirror_parity_against_python_ensemble() -> None:
    """Verify JS tree + Platt mirror matches Python ensemble on 25 samples and full X_test."""
    payload = json.loads((DOCS_DIR / "model_artifacts.json").read_text(encoding="utf-8"))
    artifact = joblib.load(ARTIFACTS_DIR / "models" / "best_failure_model.joblib")

    trees = payload["trees"]
    cal_a = float(payload["model_info"]["cal_a"])
    cal_b = float(payload["model_info"]["cal_b"])
    tau_f1 = float(payload["tau_f1"])
    feature_names = payload["feature_names"]
    sanitizer = FeatureNameSanitizer()

    # 1. 25 exported holdout samples
    df_25 = pd.DataFrame(payload["holdout_samples"])
    X_25_raw = df_25[RAW_FEATURES]
    X_25_feat = sanitizer.transform(artifact["transformer"].transform(X_25_raw))[
        feature_names
    ].to_numpy(dtype=float)

    p_js_25 = predict_js_mirror(trees, cal_a, cal_b, X_25_feat)
    p_py_25 = artifact["pipeline"].predict_proba(X_25_raw)[:, 1]
    mae_25 = float(np.mean(np.abs(p_js_25 - p_py_25)))
    agree_25 = float(np.mean((p_js_25 >= tau_f1) == (p_py_25 >= tau_f1)))

    assert agree_25 >= 0.92
    assert mae_25 <= 0.06

    # 2. Full holdout test set (n = 2,000)
    _, X_test, _, _, _, _ = get_stratified_splits()
    X_test_feat = sanitizer.transform(artifact["transformer"].transform(X_test))[
        feature_names
    ].to_numpy(dtype=float)
    p_js_all = predict_js_mirror(trees, cal_a, cal_b, X_test_feat)
    p_py_all = artifact["pipeline"].predict_proba(X_test)[:, 1]
    mae_all = float(np.mean(np.abs(p_js_all - p_py_all)))
    agree_all = float(np.mean((p_js_all >= tau_f1) == (p_py_all >= tau_f1)))

    assert mae_all <= 0.03
    assert agree_all >= 0.98


def test_five_windows_present_in_html_and_js() -> None:
    """Verify all 5 window IDs exist in index.html and are referenced in app.js."""
    html = (DOCS_DIR / "index.html").read_text(encoding="utf-8")
    js = (DOCS_DIR / "app.js").read_text(encoding="utf-8")

    for wid in WINDOW_IDS:
        assert f'id="{wid}"' in html, f"Missing id={wid} in index.html"
        assert f"#{wid}" in js, f"Missing #{wid} reference in app.js"
