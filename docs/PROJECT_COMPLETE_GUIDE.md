# Industrial Machine Failure Prediction (AI4I 2020) — Complete Project Guide

> **Purpose of this document**: A single, self-contained reference explaining the entire project end-to-end—from raw dataset exploration and physics-based feature engineering to model training, Optuna tuning, calibration, SHAP explainability, automated testing, GitHub Actions CI/CD, and every component of the live serverless web application.

---

## 1. Project Goal & Problem Statement

In industrial predictive maintenance, unplanned machine breakdowns are expensive, while false-alarm maintenance shutdowns waste technician hours. This project builds an **end-to-end, leakage-free machine learning pipeline** on the **AI4I 2020 Predictive Maintenance Dataset** and deploys it as a **100% client-side (serverless) web application** on GitHub Pages.

### Why This Dataset Is Challenging
- **Severe Class Imbalance**: Out of `10,000` machine telemetry rows, only **`339` (`3.39%`)** are failures (`Machine failure == 1`) and `9,661` (`96.61%`) are healthy. Standard accuracy is misleading (a dummy "always healthy" classifier gets `96.61%` accuracy), so the project optimizes and evaluates using **PR-AUC**, **F1**, **F2**, **ROC-AUC**, and **MCC**.
- **Non-Linear Physical Boundaries**: Failures are governed by thermal gradients, rotational shaft power, and torque × wear limits—diagonal and curved boundaries in raw sensor space that standard linear models or shallow axis-aligned decision trees struggle to isolate without engineered physics features.
- **Target Leakage Traps**: The raw CSV includes 5 post-hoc failure subtype flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) that directly reveal *why* a failure happened. Using them as input features would cheat during evaluation.
- **Stochastic Noise**: Some failures (`TWF` and `RNF`) are probabilistic rather than purely deterministic, creating an upper bound on what sensor values alone can classify with zero false positives.

---

## 2. Repository Layout (Clean Web vs. Docs Separation)

```text
Industrial-Machine-Failure-Prediction/
├── .github/workflows/
│   └── deploy-pages.yml            # CI/CD: tests, JSON export, parity check, Pages deploy
├── Dataset/
│   └── ai4i+2020+predictive+maintenance+dataset/
│       └── ai4i2020.csv            # Raw dataset (10,000 rows × 14 columns)
├── src/                            # Modular Python ML pipeline
│   ├── config.py                   # Central paths, constants, physics thresholds
│   ├── data_loader.py              # Ingestion, validation, anomaly audit, 80/20 split
│   ├── features.py                 # PhysicsFeatureEngineer + EDA physics envelope report
│   ├── train.py                    # 5-fold stratified CV benchmark (9–10 models)
│   ├── tune.py                     # Optuna TPE tuning, soft voting, Platt calibration, thresholds
│   ├── evaluate.py                 # Holdout evaluation, subtype recall, SHAP, 300-dpi charts
│   └── export_web_model.py         # Exports XGBoost trees + Platt bridge to web/model_artifacts.json
├── tests/                          # Phase-by-phase pytest verification (Phases 1–6)
├── artifacts/
│   ├── models/best_failure_model.joblib
│   ├── plots/                      # 5 publication-grade PNG figures
│   └── reports/                    # cv_benchmark.csv, tuning_summary.json, final_test_report.json
├── web/                            # Live serverless GitHub Pages frontend (tracked in Git)
│   ├── index.html                  # 5-window application shell
│   ├── styles.css                  # Light/Dark responsive UI styling
│   ├── app.js                      # Client-side tree traversal, Platt calibration & Chart.js UI
│   └── model_artifacts.json        # Exported trees, calibration params, stats, curves & 25 samples
├── docs/                           # Local-only documentation & walkthroughs (gitignored)
│   ├── phases/                     # Phase 1–6 walkthroughs & testing reports
│   └── PROJECT_COMPLETE_GUIDE.md   # This summary file
├── .gitignore                      # Ignores docs/, .venv/, caches, etc.
├── README.md                       # Public project showcase & setup guide
└── requirements.txt                # Python dependencies
```

---

## 3. Phase 1: Data Ingestion, Leakage Prevention & Label Audit

Implemented in [`src/config.py`](../src/config.py) and [`src/data_loader.py`](../src/data_loader.py).

### 3.1 Dataset Schema & Hygiene
`load_raw_dataset()` reads `ai4i2020.csv` and enforces:
1. Exact **14-column schema** and **10,000 rows**.
2. **Zero missing values** (`NaN` count must be `0`).

### 3.2 Strict Leakage Prevention
Before any splitting or modeling, `get_stratified_splits()` separates columns into three roles:
- **Dropped Identifiers (`ID_COLS`)**: `UDI`, `Product ID` — serial numbers that cause memorization.
- **Held-Out Subtype Flags (`LEAK_COLS`)**: `TWF`, `HDF`, `PWF`, `OSF`, `RNF` — kept in separate `subtypes_train` / `subtypes_test` DataFrames for **post-hoc error analysis only**, never exposed to `X_train` or `X_test`.
- **Model Input Features (`RAW_FEATURES`, 6 columns)**:
  1. `Type` (`L`, `M`, or `H` machine quality grade)
  2. `Air temperature [K]`
  3. `Process temperature [K]`
  4. `Rotational speed [rpm]`
  5. `Torque [Nm]`
  6. `Tool wear [min]`
- **Target (`TARGET_COL`)**: `Machine failure` (`0` = Healthy, `1` = Failure).

### 3.3 Stratified Split (`80/20`)
- `train_test_split(..., test_size=0.20, random_state=42, stratify=y)` produces:
  - **Training set (`X_train`)**: `8,000` rows, `6` features (`271` failures, `~3.39%`)
  - **Holdout test set (`X_test`)**: `2,000` rows, `6` features (`68` failures, `3.40%`)
- `X_test` is locked away until Phase 5 final evaluation.

### 3.4 Non-Destructive Label Anomaly Audit (`audit_label_anomalies`)
Auditing the raw 10,000 rows uncovered **27 label-consistency anomalies**:
- **18 `RNF`-only rows**: `RNF == 1` while `Machine failure == 0`.
- **9 unexplained failure rows**: `Machine failure == 1` while all 5 subtype flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) equal `0`.
These rows are documented rather than deleted so benchmarks remain faithful to the canonical AI4I 2020 dataset.

---

## 4. Phase 2: Exploratory Data Analysis (EDA) & Domain-Physics Features

Implemented in [`src/features.py`](../src/features.py).

### 4.1 Why Domain Physics Was Needed (The Tree-Split Bottleneck)
Decision trees make axis-aligned cuts (`feature <= threshold`). In raw sensor space, real mechanical failure boundaries are **diagonal or curved**:
- A temperature difference (`Process - Air < 8.6 K`) is a 45° diagonal line.
- Mechanical power (`Torque × Speed`) and overstrain (`Torque × Tool wear`) are curved hyperbolas.
- Overstrain limits depend on machine quality `Type` (`L`, `M`, `H`).

Materializing these physical equations explicitly as columns turns curved multi-sensor boundaries into single 1D thresholds.

### 4.2 `PhysicsFeatureEngineer` Transformer (6 Base → 12 Features)
Built as a stateless scikit-learn `BaseEstimator, TransformerMixin` (safe inside CV pipelines with zero data leakage) with a `use_physics` toggle for ablation testing:

1. **6 Encoded Base Features** (`use_physics=False`):
   - `Type_Encoded` (`L → 0`, `M → 1`, `H → 2`) + the 5 numeric raw sensor readings.
2. **6 Engineered Physics Features** (`use_physics=True`):
   | Feature | Formula | Physical Meaning & Failure Mode |
   | :--- | :--- | :--- |
   | **`Temp_Diff_K`** | `Process temperature [K] - Air temperature [K]` | Thermal dissipation headroom; **HDF** occurs when `< 8.6 K` and speed `< 1380 rpm`. |
   | **`Power_W`** | `Torque [Nm] × (Rotational speed [rpm] × 2π / 60)` | Mechanical shaft power in Watts; **PWF** occurs when `< 3500 W` or `> 9000 W`. |
   | **`Overstrain_Index`** | `Torque [Nm] × Tool wear [min]` | Combined load torque and accumulated wear stress. |
   | **`Strain_Ratio`** | `Overstrain_Index / OVERSTRAIN_LIMITS[Type]` (`L: 11,000`, `M: 12,000`, `H: 13,000`) | Universal normalized overstrain; **OSF** occurs when `> 1.0` regardless of machine type. |
   | **`Heat_Speed_Ratio`** | `Temp_Diff_K / Rotational speed [rpm]` | Cooling-efficiency ratio linking temperature gradient and shaft speed. |
   | **`High_Wear_Zone`** | `1` if `Tool wear [min] >= 200` else `0` | Binary flag marking the high-wear regime where **TWF** occurs (`[200, 240]` min). |

### 4.3 EDA Physics Envelope Findings (`generate_eda_physics_report`)
Evaluated strictly on the `8,000`-row training split (`271` failures) and plotted in `artifacts/plots/eda_physics_envelopes.png`:

| Physical Rule | Rows Flagged | Target Subtype | Subtype Capture Rate | Precision |
| :--- | ---: | :--- | ---: | ---: |
| `Temp_Diff_K < 8.6` | `564` | `HDF` | `86 / 86` (**100.0%**) | `17.02%` (needs speed `< 1380 rpm` too) |
| `Power_W < 3500` or `> 9000` | `82` | `PWF` | `82 / 82` (**100.0%**) | **100.00%** |
| `Strain_Ratio > 1.0` | `82` | `OSF` | `82 / 82` (**100.0%**) | **100.00%** |
| **Union of All 3 Envelopes** | `703` | All failures | `235 / 271` (**86.72%**) | `33.43%` |

This EDA proved that physics features capture **100%** of `HDF`, `PWF`, and `OSF` failures in the training set, while the remaining ~13% are stochastic `TWF`, `RNF`, or unexplained rows.

---

## 5. Phase 3: Baseline Benchmarking & Imbalance Ablation

Implemented in [`src/train.py`](../src/train.py), saved to `artifacts/reports/cv_benchmark.csv`.

All candidate models were evaluated using **5-fold Stratified Out-of-Fold (OOF) Cross-Validation** strictly on `X_train` (`n = 8,000`). Preprocessing (`RobustScaler`), feature name sanitization (`FeatureNameSanitizer`, stripping `[`, `]`, `<` for XGBoost/LightGBM), `scale_pos_weight`, and `SMOTENC` (`categorical_features=[0, 11]` inside `imblearn.pipeline.Pipeline`) were strictly isolated inside each training fold.

### Three Experimental Tracks (`n = 8,000` OOF CV)
- **Track A (Raw 6 features)**: `LogReg_Raw`, `SVM_RBF_Raw`, `RF_Raw`, `XGB_Raw`
- **Track B (Physics 12 features)**: `RF_Physics`, `XGB_Physics`, `LGBM_Physics` (+ optional `CatBoost_Physics` guarded by `HAS_CATBOOST`)
- **Track C (Imbalance Handling on `XGB_Physics`)**: `XGB_Physics_Weighted`, `XGB_Physics_SMOTENC`

### Key Takeaways from CV Results
1. **Linear/Kernel Baselines Fail on Disjoint Physics**: `LogReg_Raw` scored `0.4621` PR-AUC (`0.3136` F1) and `SVM_RBF_Raw` scored `0.6522` PR-AUC (`0.5694` F1) because one hyperplane or isotropic RBF kernel cannot separate two-sided power bounds and diagonal thermal bounds under 28.5:1 imbalance.
2. **Massive Physics Uplift**:
   - `RF_Raw` (`0.7811` PR-AUC, `0.6861` F1) → **`RF_Physics` (`0.8991` PR-AUC, `0.8916` F1)** (+0.1180 PR-AUC, +0.2055 F1).
   - `XGB_Raw` (`0.7611` PR-AUC, `0.7149` F1) → **`XGB_Physics` (`0.8476` PR-AUC, `0.8444` F1)** (+0.0865 PR-AUC, +0.1295 F1).
   - `LGBM_Physics` achieved `0.8843` PR-AUC (`0.8498` F1).
3. **Imbalance Resampling vs. Thresholding**: `XGB_Physics_SMOTENC` (`0.8684` PR-AUC, `0.8192` recall) and `XGB_Physics_Weighted` (`0.8617` PR-AUC, `0.8081` recall) improved probability ranking over unweighted `XGB_Physics`, but inflated raw probabilities at the default `0.50` cutoff (lowering precision to `0.7255` and `0.8521`), proving that **calibration + threshold tuning** was required.

---

## 6. Phase 4: Optuna Optimization, Ensembling, Calibration & Threshold Tuning

Implemented in [`src/tune.py`](../src/tune.py), saving `artifacts/models/best_failure_model.joblib` and `artifacts/reports/tuning_summary.json`.

### 6.1 Bayesian Hyperparameter Tuning (Optuna TPE)
Each of the top three tree families ran **40 Optuna TPE trials** (`seed=42`) maximizing 5-fold OOF **PR-AUC** on physics-engineered `X_train`:
- **`RandomForestClassifier` (`0.9183` OOF PR-AUC)**: Selected `n_estimators=405`, `max_depth=6`, `min_samples_split=2`, `min_samples_leaf=2`, `max_features=0.8`, `class_weight=None` (shallower bagged trees resisted overfitting noisy labels).
- **`LGBMClassifier` (`0.9042` OOF PR-AUC)**: Selected `num_leaves=47`, `max_depth=6`, `learning_rate≈0.0161`, `n_estimators=184`, `scale_pos_weight≈1.51`.
- **`XGBClassifier` (`0.8842` OOF PR-AUC)**: Selected `max_depth=4`, `learning_rate≈0.0131`, `n_estimators=355`, `min_child_weight=8`, `reg_lambda≈0.344`, `scale_pos_weight≈2.41`.

### 6.2 Weighted Soft-Voting + Sigmoid Calibration
- **Ensemble**: `VotingClassifier(estimators=[("rf", 2), ("xgb", 1), ("lgbm", 1)], voting="soft")` — weights `[2, 1, 1]` balance the strongest low-variance bagger (`RF`, weight `2`) against two complementary gradient boosters (`XGB + LGBM`, combined weight `2`).
- **Calibration**: Wrapped in `CalibratedClassifierCV(estimator=ensemble, method="sigmoid", cv=5)` (Platt scaling) so output scores represent true failure probabilities rather than distorted `scale_pos_weight` logits.
- **Calibrated OOF Performance**: **`0.9116` PR-AUC**, **`0.9798` ROC-AUC**.

### 6.3 Threshold Sweep (`[0.10, 0.90]`, step `0.01`)
Using `cross_val_predict` OOF probabilities:
- **`τ_F1 = 0.49`** (Precision/Recall Balance): OOF `Precision = 1.0000`, `Recall = 0.8413`, `F1 = 0.9138`, `MCC = 0.9147`.
- **`τ_F2 = 0.40`** (Recall-Prioritized / Safety Mode): OOF `Precision = 0.9787`, `Recall = 0.8487`, `F2 = 0.8719`, `MCC = 0.9086`.

---

## 7. Phase 5: Holdout Evaluation, Subtype Analysis & SHAP Explainability

Implemented in [`src/evaluate.py`](../src/evaluate.py), saving `artifacts/reports/final_test_report.json` and 4 300-dpi charts in `artifacts/plots/`.

### 7.1 Untouched Holdout Results (`n = 2,000`, `68` Failures)
- **Calibrated Physics Ensemble (`τ_F1 = 0.49` & `τ_F2 = 0.40`)**:
  - **Accuracy**: `0.9945`
  - **Precision**: **`1.0000`** (`0` False Positives out of `1,932` healthy samples)
  - **Recall**: **`0.8382`** (`57 / 68` failures caught)
  - **F1-Score**: **`0.9120`** | **F2-Score**: **`0.8663`**
  - **PR-AUC**: **`0.9088`** | **ROC-AUC**: **`0.9804`** | **MCC**: **`0.9130`**
  - Compared to `XGB_Raw`, False Negatives dropped by nearly half (**`21 → 11`**) and False Positives dropped to zero (**`6 → 0`**).
  - Virtually zero overfitting between 5-fold CV (`0.9116` PR-AUC) and holdout (`0.9088` PR-AUC).

### 7.2 Per-Subtype Recall & Why the `Tool wear >= 200` Advisory Rule Exists
Analyzing the `57` caught and `11` missed failures against `subtypes_test`:
- **Coupled Physics Failures (`HDF + PWF + OSF`)**: **`57 / 57 (100.0% Recall)`**
  - `HDF`: `29 / 29 (100.0%)`
  - `PWF`: `13 / 13 (100.0%)`
  - `OSF`: `16 / 16 (100.0%)`
- **Tool Wear Failure (`TWF`)**: ML-only caught `1 / 10 (10.0%)` because `TWF` occurs stochastically in `[200, 240]` min where most machines do not fail; pushing ML probability above `0.40` there would cause many false alarms. Pairing ML predictions with the deterministic **`Tool wear >= 200 min` Advisory Rule** flags 8 more `TWF` cases, raising `TWF` recall to **`9 / 10 (90.0%)`**.
- **Random Failure (`RNF`)**: `0 / 4 (0.0%)` — `RNF` is a pure 0.1% random coin flip independent of sensors.

### 7.3 Global SHAP Feature Importance (`TreeExplainer` on Tuned XGBoost)
1. `Tool wear min` — **21.13%**
2. `Rotational speed rpm` — **19.90%**
3. `Temp_Diff_K` *(engineered)* — **13.83%**
4. `Power_W` *(engineered)* — **12.99%**
5. `Strain_Ratio` *(engineered)* — **9.74%**
6. `Torque Nm` — **8.58%**
7. `High_Wear_Zone` *(engineered)* — **4.73%**
8. `Heat_Speed_Ratio` *(engineered)* — **3.04%**
9. `Air temperature K` — **2.61%**
10. `Overstrain_Index` *(engineered)* — **2.44%**
11. `Process temperature K` — **0.93%**
12. `Type_Encoded` — **0.08%**

*(The 6 engineered physics features account for **46.76%** of total SHAP attribution!)*

---

## 8. Phase 6: Serverless Export & Platt Calibration Bridge

Implemented in [`src/export_web_model.py`](../src/export_web_model.py), generating `web/model_artifacts.json` (`~171.4 KB`).

### How Python Models Run Inside a Static Browser Page
Browsers cannot execute `.joblib` scikit-learn/LightGBM files natively without heavy runtimes. To achieve zero-server inference:
1. **Normalized JSON Decision Trees**: `_export_xgb_trees()` extracts all **355 trees** from `best_xgb_fitted` and converts each node into compact dictionaries:
   - Split node: `{"f": feature_idx, "t": split_threshold, "y": yes_child_idx, "n": no_child_idx}`
   - Leaf node: `{"v": leaf_gain}`
2. **2-Parameter Platt Calibration Bridge (`cal_a`, `cal_b`)**:
   - Because `best_xgb_fitted` alone is uncalibrated and differs slightly from the 3-model soft-voting ensemble (`RF:2 + XGB:1 + LGBM:1`), `export_web_artifacts()` fits a class-balanced `LogisticRegression(C=1e6)` mapping raw `tree_sum` values onto `ensemble.predict_proba(X_train)[:, 1]`, producing **`cal_a = 1.3146`** and **`cal_b = -1.7486`**.
   - JavaScript computes `sigmoid(cal_a * tree_sum + cal_b)`, matching the full Python ensemble with **99.60% binary agreement (`1,992 / 2,000`)** and **`0.0141` MAE** on `X_test`.
3. **Bundled Payload (`web/model_artifacts.json`)**:
   - `trees` (355 trees), `cal_a`, `cal_b`, `tau_f1`, `tau_f2`, `feature_names`, `feature_stats` (`min`, `max`, `median`, `mean`, `std`, `unit` from `X_train`), `final_test_report` (holdout metrics, confusion matrices, 100-point PR/ROC curves, SHAP shares), and `holdout_samples` (`25` stratified real test rows).

---

## 9. Live Web Application Breakdown (`web/`)

Built in vanilla HTML/CSS/ES6 JS ([`web/index.html`](../web/index.html), [`web/styles.css`](../web/styles.css), [`web/app.js`](../web/app.js)) with **Chart.js** via CDN (`https://cdn.jsdelivr.net/npm/chart.js`).

### Top Navigation Bar & Theme
- Shows loaded tree count and calibrated thresholds (`Loaded 355 XGBoost trees | τ_F1=0.49 | τ_F2=0.4`).
- 5 workspace tabs switching between `#win-live`, `#win-batch`, `#win-history`, `#win-performance`, and `#win-physics`.
- **Light/Dark Mode Toggle** (`data-theme="dark"` default).

### Window 1: Live Analysis (`#win-live`)
- **Sensor Telemetry Inputs**:
  - `Machine Quality Type` dropdown (`L`, `M`, `H` with overstrain limits shown).
  - 5 continuous sliders: `Air temperature [K]` (`295–305`), `Process temperature [K]` (`305–315`), `Rotational speed [rpm]` (`1150–2900`), `Torque [Nm]` (`3.5–77.0`), `Tool wear [min]` (`0–260`).
- **Presets (`Preset: Normal`, `HDF`, `PWF`, `OSF`, `TWF`)**:
  - Rather than using synthetic dummy numbers, clicking any preset searches `MODEL.holdout_samples` (the 25 real stratified rows exported from `X_test`: `10 Normal`, `4 HDF`, `4 PWF`, `4 OSF`, `3 TWF`) for the matching `true_subtype`, populates all 6 inputs, and triggers live inference immediately.
- **Decision Threshold Mode**:
  - `Balanced τ_F1` (`0.49`), `High-Recall τ_F2` (`0.40`), plus a custom threshold slider (`0.10–0.90`).
- **Calibrated Failure Probability & 3-Tier Status Badge**:
  - **`CRITICAL FAILURE`** (red): `prob >= tau`
  - **`WEAR ADVISORY`** (amber): `prob < tau` AND `Tool wear >= 200 min`
  - **`HEALTHY`** (green): `prob < tau` AND `Tool wear < 200 min`
- **Derived Domain-Physics Telemetry Grid**: 6 live tiles (`Temp_Diff_K`, `Power_W`, `Overstrain_Index`, `Strain_Ratio`, `Heat_Speed_Ratio`, `High_Wear_Zone`), highlighting red/alert when a physical limit is breached.
- **Maintenance Action & Root-Cause Advisory**: Dynamically diagnoses `HDF`, `PWF`, `OSF`, and `TWF` threshold violations into actionable technician recommendations, with an operator note field and **Save Run** button writing to `localStorage`.
- **Local Feature Deviation Attributions (Z-Score)**: Horizontal bar chart plotting the top 8 features farthest from their training-set mean (`(x - mean) / std`), showing whether each input is unusually high (red) or low (blue).

### Window 2: Batch Simulator & CSV Upload (`#win-batch`)
- **Run 25-Sample Holdout Batch**: Runs client-side inference on all 25 stratified holdout samples (loaded automatically on startup too).
- **Upload Telemetry CSV**: Parses any user-uploaded `.csv` containing the 6 raw columns (`Type`, temperatures, speed, torque, wear) in-browser via `parseCSVText()`.
- **KPI Summary Cards**: `Total Samples`, `Critical Failures`, `Wear Advisories`, `Mean Failure Prob`.
- **Status Filter & Export**: Filter table rows by status (`ALL`, `CRITICAL FAILURE`, `WEAR ADVISORY`, `HEALTHY`) and download results as `batch_predictions.csv`.

### Window 3: Records & Audit History (`#win-history`)
- Persists every saved Live Analysis run in browser `localStorage` under key `ai4i_test_history_v1`.
- Displays timestamp, machine type, speed/torque/wear, power, strain ratio, failure probability, threshold, status badge, and operator note.
- Supports status filtering, **Export CSV** (`audit_history.csv`), **Export JSON** (`audit_history.json`), and **Clear Log**.

### Window 4: Model Benchmarks (`#win-performance`)
- **Holdout Model Comparison Chart**: Grouped bar chart (`Precision`, `Recall`, `F1`, `PR-AUC`) across all 7 evaluated holdout configurations.
- **Interactive Confusion Matrix**: Dropdown selector displaying `TN`, `FP`, `FN`, `TP` counts for any evaluated model (defaulting to `Calibrated_Physics_Ensemble (tau_f1)`).
- **PR & ROC Curve Charts**: Interactive 100-point curves comparing `XGB_Raw`, `RF_Physics_Default`, and `Calibrated_Physics_Ensemble`.
- **Holdout Ablation Table**: Full 8-metric comparison table (`Accuracy`, `Precision`, `Recall`, `F1`, `F2`, `PR-AUC`, `ROC-AUC`, `MCC`).

### Window 5: Physics & SHAP (`#win-physics`)
- **Global SHAP Attribution Chart**: Horizontal bar chart of all 12 features' normalized `%` importance from `TreeExplainer`.
- **Power Envelope (`Torque vs. Speed`)**: Plots the `3500 W` lower and `9000 W` upper iso-power curves alongside a live marker that moves in real time as you adjust sliders in Window 1.
- **Overstrain Envelope (`Torque vs. Tool Wear`)**: Plots the `L` (`11,000`), `M` (`12,000`), and `H` (`13,000`) hyperbolas alongside the live operating point marker.

---

## 10. Automated Testing & GitHub Actions CI/CD

### 10.1 Phase-by-Phase `pytest` Verification (`tests/`)
1. **[`tests/test_phase_1.py`](../tests/test_phase_1.py)**: Asserts `10,000 × 14` schema, `0` missing values, `(8000, 6)/(2000, 6)` split shapes, zero `ID_COLS`/`LEAK_COLS` leakage, `0.0339 ± 0.001` class rate, and `27` audited anomalies (`18` RNF-only + `9` unexplained).
2. **[`tests/test_phase_2.py`](../tests/test_phase_2.py)**: Verifies `6` vs `12` column counts, exact hand-calculated physics math on synthetic rows (`Power_W ≈ 7853.98 W`, `Strain_Ratio == 1.0`), `Pipeline` compatibility, and `eda_physics_envelopes.png` generation.
3. **[`tests/test_phase_3.py`](../tests/test_phase_3.py)**: Verifies metric calculation on synthetic arrays, runs `run_benchmark()`, checks `cv_benchmark.csv` schema/NaN-freedom/descending PR-AUC sort, and asserts physics uplift (`XGB_Physics > XGB_Raw` on PR-AUC and F1).
4. **[`tests/test_phase_4.py`](../tests/test_phase_4.py)**: Verifies `best_failure_model.joblib` keys and `tuning_summary.json`, checks `0.10 <= tau_f2 <= tau_f1 <= 0.90`, OOF `PR-AUC >= 0.90`, and valid `[0, 1]` calibrated probabilities summing to `1.0`.
5. **[`tests/test_phase_5.py`](../tests/test_phase_5.py)**: Verifies `final_test_report.json` and 4 plots (`> 10 KB`), holdout `F1 >= 0.86`, `PR-AUC >= 0.90`, coupled physics recall `>= 0.90`, and SHAP percentages across 12 features summing to `100.0% ± 0.1%`.
6. **[`tests/test_phase_6.py`](../tests/test_phase_6.py)**: Verifies `web/` assets exist and `model_artifacts.json < 2 MB` (`355` trees, `25` samples, `12` features), validates JS tree + Platt parity against Python (`agree >= 0.92`, `MAE <= 0.06` on 25 presets; `agree >= 0.98`, `MAE <= 0.03` on full `n = 2,000` holdout), and checks all 5 window IDs (`#win-live`, `#win-batch`, `#win-history`, `#win-performance`, `#win-physics`) exist in both `web/index.html` and `web/app.js`.

### 10.2 GitHub Actions Pipeline ([`.github/workflows/deploy-pages.yml`](../.github/workflows/deploy-pages.yml))
- **Triggers**: `push` or `pull_request` on `master` / `main`, plus manual `workflow_dispatch` with an optional `retrain_models` boolean toggle.
- **Job 1 (`build-and-verify`)**:
  1. Sets up Python `3.11` with pip caching and installs `requirements.txt`.
  2. Optionally re-runs `src.train`, `src.tune`, `src.evaluate` (and `test_phase_3.py`) if `retrain_models == true`.
  3. Runs `pytest` for Phases 1, 2, 4, and 5.
  4. Runs `python -m src.export_web_model` to refresh `web/model_artifacts.json`.
  5. Confirms `web/index.html`, `web/styles.css`, `web/app.js`, and `web/model_artifacts.json` exist, then runs `tests/test_phase_6.py`.
  6. Creates `web/.nojekyll` and uploads `web/` via `actions/upload-pages-artifact@v3` (on non-PR runs).
- **Job 2 (`deploy`)**:
  - Deploys the uploaded artifact to the `github-pages` environment via `actions/deploy-pages@v4`.
