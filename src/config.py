"""Central configuration for the Industrial Machine Failure Prediction project."""

from pathlib import Path

ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DATA_PATH: Path = ROOT_DIR / "Dataset" / "ai4i+2020+predictive+maintenance+dataset" / "ai4i2020.csv"
ARTIFACTS_DIR: Path = ROOT_DIR / "artifacts"
DOCS_DIR: Path = ROOT_DIR / "docs"

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5

ID_COLS: list[str] = ["UDI", "Product ID"]
LEAK_COLS: list[str] = ["TWF", "HDF", "PWF", "OSF", "RNF"]
RAW_FEATURES: list[str] = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET_COL: str = "Machine failure"

OVERSTRAIN_LIMITS: dict[str, float] = {"L": 11000.0, "M": 12000.0, "H": 13000.0}
POWER_BOUNDS_W: tuple[float, float] = (3500.0, 9000.0)
TEMP_DIFF_LIMIT_K: float = 8.6
SPEED_LIMIT_RPM: float = 1380.0
WEAR_ADVISORY_MIN: int = 200

