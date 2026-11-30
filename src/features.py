"""Domain-physics feature engineering and exploratory diagnostic reporting."""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import (
    ARTIFACTS_DIR,
    OVERSTRAIN_LIMITS,
    POWER_BOUNDS_W,
    SPEED_LIMIT_RPM,
    TEMP_DIFF_LIMIT_K,
    WEAR_ADVISORY_MIN,
)

TYPE_ENCODING_MAP: dict[str, int] = {"L": 0, "M": 1, "H": 2}

BASE_FEATURES: list[str] = [
    "Type_Encoded",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

PHYSICS_FEATURES: list[str] = [
    "Temp_Diff_K",
    "Power_W",
    "Overstrain_Index",
    "Strain_Ratio",
    "Heat_Speed_Ratio",
    "High_Wear_Zone",
]


class PhysicsFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer encoding machine type and domain-physics features."""

    def __init__(self, use_physics: bool = True) -> None:
        self.use_physics = use_physics

    def fit(self, X: pd.DataFrame, y: Any = None) -> "PhysicsFeatureEngineer":
        """Stateless fit recording input feature names for scikit-learn compatibility."""
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform raw sensor inputs into numeric base and optional physics features."""
        df = X.copy()

        raw_type = df["Type"]
        type_encoded = raw_type.map(TYPE_ENCODING_MAP)
        if type_encoded.isna().any():
            unknown = raw_type[type_encoded.isna()].unique().tolist()
            raise ValueError(f"Unknown Type values encountered: {unknown}")

        out = pd.DataFrame(index=df.index)
        out["Type_Encoded"] = type_encoded.astype(int)
        for col in BASE_FEATURES[1:]:
            out[col] = df[col].astype(float)

        if not self.use_physics:
            return out[BASE_FEATURES]

        temp_diff = out["Process temperature [K]"] - out["Air temperature [K]"]
        power_w = out["Torque [Nm]"] * (out["Rotational speed [rpm]"] * 2.0 * np.pi / 60.0)
        overstrain_index = out["Torque [Nm]"] * out["Tool wear [min]"]
        strain_limits = raw_type.map(OVERSTRAIN_LIMITS).astype(float)
        strain_ratio = overstrain_index / strain_limits
        heat_speed_ratio = temp_diff / out["Rotational speed [rpm]"]
        high_wear_zone = (out["Tool wear [min]"] >= WEAR_ADVISORY_MIN).astype(int)

        out["Temp_Diff_K"] = temp_diff
        out["Power_W"] = power_w
        out["Overstrain_Index"] = overstrain_index
        out["Strain_Ratio"] = strain_ratio
        out["Heat_Speed_Ratio"] = heat_speed_ratio
        out["High_Wear_Zone"] = high_wear_zone

        return out[BASE_FEATURES + PHYSICS_FEATURES]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return exact output feature names based on `use_physics`."""
        cols = BASE_FEATURES + PHYSICS_FEATURES if self.use_physics else BASE_FEATURES
        return np.asarray(cols, dtype=object)


def _compute_capture_stats(
    mask: pd.Series,
    y_train: pd.Series,
    subtype_series: pd.Series,
) -> dict[str, float | int]:
    """Compute trigger count, overall failure capture rate, and subtype capture rate."""
    total_failures = int((y_train == 1).sum())
    total_subtype = int((subtype_series == 1).sum())
    flagged_count = int(mask.sum())
    captured_failures = int((mask & (y_train == 1)).sum())
    captured_subtype = int((mask & (subtype_series == 1)).sum())

    return {
        "flagged_count": flagged_count,
        "captured_failures": captured_failures,
        "failure_capture_rate": captured_failures / total_failures if total_failures else 0.0,
        "captured_subtype": captured_subtype,
        "subtype_total": total_subtype,
        "subtype_capture_rate": captured_subtype / total_subtype if total_subtype else 0.0,
        "precision": captured_failures / flagged_count if flagged_count else 0.0,
    }


def generate_eda_physics_report(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    subtypes_train: pd.DataFrame,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Compute empirical threshold capture rates on training data and save 3-panel plot."""
    engineer = PhysicsFeatureEngineer(use_physics=True)
    X_phys = engineer.fit_transform(X_train)

    temp_mask = X_phys["Temp_Diff_K"] < TEMP_DIFF_LIMIT_K
    power_mask = (X_phys["Power_W"] < POWER_BOUNDS_W[0]) | (
        X_phys["Power_W"] > POWER_BOUNDS_W[1]
    )
    strain_mask = X_phys["Strain_Ratio"] > 1.0
    union_mask = temp_mask | power_mask | strain_mask

    report: dict[str, Any] = {
        "n_train": int(len(X_train)),
        "total_failures": int((y_train == 1).sum()),
        "temp_diff_lt_8_6": _compute_capture_stats(temp_mask, y_train, subtypes_train["HDF"]),
        "power_out_of_bounds": _compute_capture_stats(power_mask, y_train, subtypes_train["PWF"]),
        "strain_ratio_gt_1_0": _compute_capture_stats(strain_mask, y_train, subtypes_train["OSF"]),
        "union_all_envelopes": {
            "flagged_count": int(union_mask.sum()),
            "captured_failures": int((union_mask & (y_train == 1)).sum()),
            "failure_capture_rate": (
                int((union_mask & (y_train == 1)).sum()) / int((y_train == 1).sum())
                if int((y_train == 1).sum())
                else 0.0
            ),
            "precision": (
                int((union_mask & (y_train == 1)).sum()) / int(union_mask.sum())
                if int(union_mask.sum())
                else 0.0
            ),
        },
    }

    plot_path = Path(output_path) if output_path else ARTIFACTS_DIR / "plots" / "eda_physics_envelopes.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    normal_mask = y_train == 0
    fail_mask = y_train == 1

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), dpi=150)

    # Panel 1: Heat Dissipation Envelope (Temp_Diff_K vs Rotational speed)
    ax = axes[0]
    ax.scatter(
        X_phys.loc[normal_mask, "Rotational speed [rpm]"],
        X_phys.loc[normal_mask, "Temp_Diff_K"],
        s=10,
        alpha=0.25,
        color="#4C78A8",
        label="Normal (y=0)",
    )
    ax.scatter(
        X_phys.loc[fail_mask, "Rotational speed [rpm]"],
        X_phys.loc[fail_mask, "Temp_Diff_K"],
        s=22,
        alpha=0.85,
        color="#E45756",
        label="Failure (y=1)",
    )
    ax.axhline(TEMP_DIFF_LIMIT_K, color="#222222", linestyle="--", linewidth=1.2, label=f"Temp Diff = {TEMP_DIFF_LIMIT_K} K")
    ax.axvline(SPEED_LIMIT_RPM, color="#666666", linestyle=":", linewidth=1.2, label=f"Speed = {SPEED_LIMIT_RPM:.0f} rpm")
    ax.set_title("Heat Dissipation Envelope (HDF)")
    ax.set_xlabel("Rotational speed [rpm]")
    ax.set_ylabel("Temp_Diff_K [K]")
    ax.legend(fontsize=8, loc="upper right")

    # Panel 2: Power Envelope (Torque vs Rotational speed with iso-power curves)
    ax = axes[1]
    ax.scatter(
        X_phys.loc[normal_mask, "Rotational speed [rpm]"],
        X_phys.loc[normal_mask, "Torque [Nm]"],
        s=10,
        alpha=0.25,
        color="#4C78A8",
        label="Normal (y=0)",
    )
    ax.scatter(
        X_phys.loc[fail_mask, "Rotational speed [rpm]"],
        X_phys.loc[fail_mask, "Torque [Nm]"],
        s=22,
        alpha=0.85,
        color="#E45756",
        label="Failure (y=1)",
    )
    rpm_grid = np.linspace(
        float(X_phys["Rotational speed [rpm]"].min()),
        float(X_phys["Rotational speed [rpm]"].max()),
        200,
    )
    omega_grid = rpm_grid * 2.0 * np.pi / 60.0
    ax.plot(rpm_grid, POWER_BOUNDS_W[0] / omega_grid, color="#222222", linestyle="--", linewidth=1.2, label="Power = 3500 W")
    ax.plot(rpm_grid, POWER_BOUNDS_W[1] / omega_grid, color="#F58518", linestyle="--", linewidth=1.2, label="Power = 9000 W")
    ax.set_title("Mechanical Power Envelope (PWF)")
    ax.set_xlabel("Rotational speed [rpm]")
    ax.set_ylabel("Torque [Nm]")
    ax.set_ylim(0, float(X_phys["Torque [Nm]"].max()) * 1.08)
    ax.legend(fontsize=8, loc="upper right")

    # Panel 3: Overstrain Envelope (Strain_Ratio vs Tool wear)
    ax = axes[2]
    ax.scatter(
        X_phys.loc[normal_mask, "Tool wear [min]"],
        X_phys.loc[normal_mask, "Strain_Ratio"],
        s=10,
        alpha=0.25,
        color="#4C78A8",
        label="Normal (y=0)",
    )
    ax.scatter(
        X_phys.loc[fail_mask, "Tool wear [min]"],
        X_phys.loc[fail_mask, "Strain_Ratio"],
        s=22,
        alpha=0.85,
        color="#E45756",
        label="Failure (y=1)",
    )
    ax.axhline(1.0, color="#222222", linestyle="--", linewidth=1.2, label="Strain_Ratio = 1.0")
    ax.axvline(WEAR_ADVISORY_MIN, color="#666666", linestyle=":", linewidth=1.2, label=f"Wear = {WEAR_ADVISORY_MIN} min")
    ax.set_title("Overstrain & Wear Envelope (OSF / TWF)")
    ax.set_xlabel("Tool wear [min]")
    ax.set_ylabel("Strain_Ratio")
    ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("AI4I 2020 Training Set: Domain-Physics Failure Envelopes", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    report["plot_path"] = str(plot_path)
    return report

