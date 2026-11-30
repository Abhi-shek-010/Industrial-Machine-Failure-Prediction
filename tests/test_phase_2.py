"""Phase 2 verification suite: domain-physics feature engineering and EDA diagnostics."""

import math

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.config import ARTIFACTS_DIR
from src.data_loader import get_stratified_splits
from src.features import (
    BASE_FEATURES,
    PHYSICS_FEATURES,
    PhysicsFeatureEngineer,
    generate_eda_physics_report,
)


def test_feature_counts_and_column_ordering() -> None:
    """Verify 6 base features when use_physics=False and 12 when use_physics=True."""
    X_train, _, _, _, _, _ = get_stratified_splits()

    eng_base = PhysicsFeatureEngineer(use_physics=False)
    X_base = eng_base.fit_transform(X_train)
    assert X_base.shape == (8000, 6)
    assert list(X_base.columns) == BASE_FEATURES
    assert list(eng_base.get_feature_names_out()) == BASE_FEATURES

    eng_phys = PhysicsFeatureEngineer(use_physics=True)
    X_phys = eng_phys.fit_transform(X_train)
    assert X_phys.shape == (8000, 12)
    assert list(X_phys.columns) == BASE_FEATURES + PHYSICS_FEATURES
    assert list(eng_phys.get_feature_names_out()) == BASE_FEATURES + PHYSICS_FEATURES


def test_synthetic_physics_equations() -> None:
    """Verify exact mathematical accuracy on synthetic sensor rows."""
    synthetic = pd.DataFrame(
        [
            {
                "Type": "L",
                "Air temperature [K]": 298.0,
                "Process temperature [K]": 308.0,
                "Rotational speed [rpm]": 1500.0,
                "Torque [Nm]": 50.0,
                "Tool wear [min]": 199.0,
            },
            {
                "Type": "L",
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 308.0,
                "Rotational speed [rpm]": 1200.0,
                "Torque [Nm]": 100.0,
                "Tool wear [min]": 110.0,
            },
            {
                "Type": "M",
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 309.0,
                "Rotational speed [rpm]": 1000.0,
                "Torque [Nm]": 60.0,
                "Tool wear [min]": 200.0,
            },
            {
                "Type": "H",
                "Air temperature [K]": 301.0,
                "Process temperature [K]": 310.0,
                "Rotational speed [rpm]": 2000.0,
                "Torque [Nm]": 65.0,
                "Tool wear [min]": 200.0,
            },
        ]
    )

    out = PhysicsFeatureEngineer(use_physics=True).fit_transform(synthetic)

    # Row 0: Power_W = 50 * (1500 * 2*pi / 60) ≈ 7853.9816 W, High_Wear_Zone == 0
    assert math.isclose(out.loc[0, "Power_W"], 7853.981633974483, rel_tol=1e-6)
    assert out.loc[0, "Temp_Diff_K"] == 10.0
    assert math.isclose(out.loc[0, "Heat_Speed_Ratio"], 10.0 / 1500.0, rel_tol=1e-9)
    assert out.loc[0, "High_Wear_Zone"] == 0
    assert out.loc[0, "Type_Encoded"] == 0

    # Row 1: Type='L', Torque=100, Wear=110 -> Overstrain=11000, Strain_Ratio == 1.0
    assert out.loc[1, "Overstrain_Index"] == 11000.0
    assert out.loc[1, "Strain_Ratio"] == 1.0

    # Row 2: Type='M' (limit 12000), Torque=60, Wear=200 -> Strain_Ratio == 1.0, High_Wear_Zone == 1
    assert out.loc[2, "Type_Encoded"] == 1
    assert out.loc[2, "Strain_Ratio"] == 1.0
    assert out.loc[2, "High_Wear_Zone"] == 1

    # Row 3: Type='H' (limit 13000), Torque=65, Wear=200 -> Strain_Ratio == 1.0
    assert out.loc[3, "Type_Encoded"] == 2
    assert out.loc[3, "Strain_Ratio"] == 1.0


def test_sklearn_pipeline_compatibility_and_finiteness() -> None:
    """Verify Pipeline(PhysicsFeatureEngineer -> RobustScaler -> RandomForest) fits cleanly."""
    X_train, X_test, y_train, _, _, _ = get_stratified_splits()

    eng = PhysicsFeatureEngineer(use_physics=True)
    X_transformed = eng.fit_transform(X_train)
    assert not X_transformed.isna().any().any()
    assert np.isfinite(X_transformed.to_numpy()).all()

    pipe = Pipeline(
        steps=[
            ("physics", PhysicsFeatureEngineer(use_physics=True)),
            ("scaler", RobustScaler()),
            ("clf", RandomForestClassifier(n_estimators=10, random_state=42)),
        ]
    )
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)
    assert probs.shape == (2000, 2)
    assert np.isfinite(probs).all()


def test_eda_physics_report_generates_plot() -> None:
    """Verify EDA physics report computes metrics and writes a non-empty PNG."""
    X_train, _, y_train, _, subtypes_train, _ = get_stratified_splits()
    report = generate_eda_physics_report(X_train, y_train, subtypes_train)

    plot_path = ARTIFACTS_DIR / "plots" / "eda_physics_envelopes.png"
    assert plot_path.exists()
    assert plot_path.stat().st_size > 0
    assert report["n_train"] == 8000
    assert report["total_failures"] == int((y_train == 1).sum())

