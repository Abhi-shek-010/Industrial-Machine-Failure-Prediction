<div align="center">

# ⚙️ Industrial Machine Failure Prediction (AI4I 2020)

**Leakage-Free, Physics-Informed Predictive Maintenance & Serverless Client-Side Inference**

[![Build, Verify & Deploy GitHub Pages](https://github.com/Abhi-shek-010/Industrial-Machine-Failure-Prediction/actions/workflows/deploy-pages.yml/badge.svg)](https://github.com/Abhi-shek-010/Industrial-Machine-Failure-Prediction/actions/workflows/deploy-pages.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Calibrated%20Ensemble-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Optuna%20Tuned-189AB4)
![LightGBM](https://img.shields.io/badge/LightGBM-Optuna%20Tuned-2E8B57)
![SHAP](https://img.shields.io/badge/Explainability-SHAP%20TreeExplainer-6A1B9A)
![GitHub Pages](https://img.shields.io/badge/Deployment-GitHub%20Pages%20Actions-222222?logo=githubpages&logoColor=white)

[**🌐 Live Demo (GitHub Pages)**](https://abhi-shek-010.github.io/Industrial-Machine-Failure-Prediction/) · [**📊 Evaluation Report**](artifacts/reports/final_test_report.json) · [**⚙️ CI/CD Workflow**](.github/workflows/deploy-pages.yml)

</div>

---

## 🎯 Key Results at a Glance

| Metric (`n = 2,000` Holdout, `68` Failures) | Baseline (`XGB_Raw`) | **Calibrated Physics Ensemble (`τ_F1 = 0.49`)** | Gain |
| :--- | :---: | :---: | :---: |
| **Precision** | `0.8868` | **`1.0000`** (`0` False Alarms) | `+0.1132` |
| **Recall** | `0.6912` | **`0.8382`** (`57 / 68` Caught) | `+0.1470` |
| **F1-Score** | `0.7769` | **`0.9120`** | `+0.1351` |
| **PR-AUC** | `0.8156` | **`0.9088`** | `+0.0932` |
| **ROC-AUC** | `0.9691` | **`0.9804`** | `+0.0113` |
| **Matthews Correlation (MCC)** | `0.7764` | **`0.9130`** | `+0.1366` |
| **False Negatives (Missed Failures)** | `21` | **`11`** | **`-47.6%`** |
| **Coupled Physics Failures (`HDF + PWF + OSF`)** | — | **`57 / 57 (100.0%)`** | Perfect Recall |
| **`TWF` Recall w/ Wear Advisory (`≥ 200 min`)** | — | **`9 / 10 (90.0%)`** (`1/10` ML-only) | `+80.0%` |

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A[("AI4I 2020 CSV<br/>10,000 rows × 14 cols")] --> B["Phase 1: Ingestion<br/>Drop IDs & Leak Subtypes<br/>Stratified 80/20 Split"]
    B --> C["Phase 2: Physics Features<br/>Temp_Diff_K, Power_W,<br/>Strain_Ratio, Heat_Speed_Ratio"]
    C --> D["Phase 3: 5-Fold OOF CV<br/>9 Models Across 3 Tracks"]
    C --> E["Phase 4: Optuna TPE (40×3)<br/>RF:2 + XGB:1 + LGBM:1<br/>Sigmoid Platt Calibration"]
    E --> F["Phase 5: Holdout & SHAP<br/>n=2,000 Test + 300-dpi Plots"]
    E --> G["Phase 6: Serverless Export<br/>Normalized XGB Trees +<br/>Platt Bridge JSON"]
    G --> H["GitHub Actions CI/CD<br/>Verify Parity & Deploy<br/>to GitHub Pages"]
```

---

## 🔬 Engineering Highlights

### 1. Leakage-Free Ingestion & Label Auditing (`src/data_loader.py`)
- Enforces exact 14-column schema validation and zero missing values on the **AI4I 2020 Predictive Maintenance Dataset** (`10,000` rows, `3.39%` failure rate).
- Strips identifier columns (`UDI`, `Product ID`) and post-hoc failure subtype flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) from model inputs `X`, preserving subtypes separately for post-hoc error analysis.
- Audits known dataset label anomalies without mutating ground truth (`18` `RNF`-only rows with `Machine failure == 0` and `9` unexplained failures with all subtype flags `0`; `27` total).

### 2. Domain-Physics Feature Engineering (`src/features.py`)
A custom scikit-learn `PhysicsFeatureEngineer` transformer expands the `6` encoded base sensor inputs into `12` physically grounded features inside every pipeline (zero train/test leakage):

| Engineered Feature | Physical Formulation | Failure Mode Addressed |
| :--- | :--- | :--- |
| `Temp_Diff_K` | `Process temperature [K] - Air temperature [K]` | **HDF** (`< 8.6 K` at speed `< 1380 rpm`) |
| `Power_W` | `Torque [Nm] × (Rotational speed [rpm] × 2π / 60)` | **PWF** (`< 3500 W` or `> 9000 W`) |
| `Overstrain_Index` | `Torque [Nm] × Tool wear [min]` | **OSF** mechanical fatigue load |
| `Strain_Ratio` | `Overstrain_Index / Limit[Type]` (`L:11k`, `M:12k`, `H:13k`) | **OSF** normalized failure boundary (`> 1.0`) |
| `Heat_Speed_Ratio` | `Temp_Diff_K / Rotational speed [rpm]` | Coupled thermal-rotational dissipation |
| `High_Wear_Zone` | `1` if `Tool wear [min] >= 200` else `0` | **TWF** stochastic wear advisory threshold |

<p align="center">
  <img src="artifacts/plots/eda_physics_envelopes.png" alt="Domain-Physics Failure Envelopes" width="95%" />
</p>

### 3. Tuned & Calibrated Ensemble (`src/tune.py`)
- **Optuna TPE Optimization**: `40` trials per family maximizing 5-fold stratified OOF PR-AUC:
  - `RandomForestClassifier`: `0.9183` OOF PR-AUC
  - `LGBMClassifier`: `0.9042` OOF PR-AUC
  - `XGBClassifier`: `0.8842` OOF PR-AUC
- **Calibrated Soft-Voting Ensemble**: `VotingClassifier(weights=[2, 1, 1])` wrapped in `CalibratedClassifierCV(method="sigmoid", cv=5)` achieving **`0.9116` OOF PR-AUC** and **`0.9798` OOF ROC-AUC**.
- **Threshold Sweep (`[0.10, 0.90]`)**: Selects `τ_F1 = 0.49` (precision-balanced F1) and `τ_F2 = 0.40` (recall-prioritized F2).

### 4. Serverless Client-Side Inference (`src/export_web_model.py`)
Exports the Optuna-tuned XGBoost booster as compact normalized decision trees alongside a 2-parameter **Platt Calibration Bridge** (`cal_a`, `cal_b` fitted to mirror the calibrated ensemble probabilities), feature statistics, holdout evaluation curves, and `25` stratified holdout samples into `web/model_artifacts.json` — enabling 100% browser-based inference with zero backend server.

---

## 📊 Visual Showcase & Benchmarks

### Model Comparison & Confusion Matrices
<p align="center">
  <img src="artifacts/plots/model_comparison.png" alt="Holdout Model Comparison" width="49%" />
  <img src="artifacts/plots/confusion_matrices.png" alt="Holdout Confusion Matrices" width="49%" />
</p>

### Precision-Recall, ROC Curves & SHAP Explainability
<p align="center">
  <img src="artifacts/plots/pr_and_roc_curves.png" alt="PR and ROC Curves" width="49%" />
  <img src="artifacts/plots/shap_summary.png" alt="SHAP Summary Plot" width="49%" />
</p>

<details>
<summary><strong>📋 Phase 3: 5-Fold Stratified OOF Cross-Validation Benchmark (n = 8,000)</strong></summary>

| Model | Track | Accuracy | Precision | Recall | F1 | F2 | PR-AUC | ROC-AUC | MCC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `RF_Physics` | Track B (Physics) | 0.9933 | 0.9780 | 0.8192 | 0.8916 | 0.8467 | **0.8991** | **0.9760** | 0.8918 |
| `LGBM_Physics` | Track B (Physics) | 0.9905 | 0.9149 | 0.7934 | 0.8498 | 0.8150 | 0.8843 | 0.9755 | 0.8472 |
| `XGB_Physics_SMOTENC` | Track C (Imbalance) | 0.9834 | 0.7255 | 0.8192 | 0.7695 | 0.7986 | 0.8684 | 0.9729 | 0.7624 |
| `XGB_Physics_Weighted` | Track C (Imbalance) | 0.9888 | 0.8521 | 0.8081 | 0.8295 | 0.8166 | 0.8617 | 0.9729 | 0.8240 |
| `XGB_Physics` | Track B (Physics) | 0.9900 | 0.8930 | 0.8007 | 0.8444 | 0.8176 | 0.8476 | 0.9714 | 0.8405 |
| `RF_Raw` | Track A (Raw) | 0.9825 | 0.8743 | 0.5646 | 0.6861 | 0.6076 | 0.7811 | 0.9664 | 0.6947 |
| `XGB_Raw` | Track A (Raw) | 0.9828 | 0.8122 | 0.6384 | 0.7149 | 0.6669 | 0.7611 | 0.9666 | 0.7116 |
| `SVM_RBF_Raw` | Track A (Raw) | 0.9768 | 0.7640 | 0.4539 | 0.5694 | 0.4940 | 0.6522 | 0.9488 | 0.5784 |
| `LogReg_Raw` | Track A (Raw) | 0.9710 | 0.7910 | 0.1956 | 0.3136 | 0.2302 | 0.4621 | 0.8926 | 0.3846 |

</details>

<details>
<summary><strong>📋 Phase 5: Holdout Test Set Evaluation (n = 2,000, 68 Failures) & Subtype Breakdown</strong></summary>

| Model | Threshold | Precision | Recall | F1 | F2 | PR-AUC | ROC-AUC | MCC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Calibrated_Physics_Ensemble`** | `0.49` (`τ_F1`) | **1.0000** | **0.8382** | **0.9120** | **0.8663** | **0.9088** | 0.9804 | **0.9130** |
| **`Calibrated_Physics_Ensemble`** | `0.40` (`τ_F2`) | **1.0000** | **0.8382** | **0.9120** | **0.8663** | **0.9088** | 0.9804 | **0.9130** |
| `RF_Physics_Default` | `0.50` | 0.9649 | 0.8088 | 0.8800 | 0.8359 | 0.8937 | **0.9813** | 0.8798 |
| `XGB_Physics_Default` | `0.50` | 0.9000 | 0.7941 | 0.8438 | 0.8133 | 0.8754 | 0.9716 | 0.8404 |
| `XGB_Raw` | `0.50` | 0.8868 | 0.6912 | 0.7769 | 0.7231 | 0.8156 | 0.9691 | 0.7764 |
| `RF_Raw` | `0.50` | 0.8776 | 0.6324 | 0.7350 | 0.6698 | 0.8183 | 0.9684 | 0.7377 |
| `LogReg_Raw` | `0.50` | 0.6364 | 0.1029 | 0.1772 | 0.1237 | 0.4241 | 0.8995 | 0.2472 |

**Per-Subtype Holdout Recall (`τ_F1 = 0.49`):**
- **HDF (Heat Dissipation Failure):** `29 / 29 (100.0%)`
- **PWF (Power Failure):** `13 / 13 (100.0%)`
- **OSF (Overstrain Failure):** `16 / 16 (100.0%)`
- **TWF (Tool Wear Failure):** `1 / 10 (10.0%)` ML-only → **`9 / 10 (90.0%)`** with `Tool wear >= 200 min` advisory rule
- **RNF (Random Failure):** `0 / 4 (0.0%)` (inherently stochastic noise)

</details>

<details>
<summary><strong>🧠 Top SHAP Global Feature Attributions (TreeExplainer on Tuned XGBoost)</strong></summary>

| Rank | Feature | Mean `|SHAP|` | Importance Share |
| :---: | :--- | ---: | ---: |
| 1 | `Tool wear min` | `0.6571` | **21.13%** |
| 2 | `Rotational speed rpm` | `0.6189` | **19.90%** |
| 3 | `Temp_Diff_K` *(physics)* | `0.4303` | **13.83%** |
| 4 | `Power_W` *(physics)* | `0.4040` | **12.99%** |
| 5 | `Strain_Ratio` *(physics)* | `0.3028` | **9.74%** |
| 6 | `Torque Nm` | `0.2669` | **8.58%** |

</details>

---

## 📁 Repository Structure

```text
Industrial-Machine-Failure-Prediction/
├── .github/workflows/
│   └── deploy-pages.yml            # CI/CD: verify tests, export web JSON, deploy GitHub Pages
├── Dataset/
│   └── ai4i+2020+predictive+maintenance+dataset/
│       └── ai4i2020.csv            # Raw AI4I 2020 benchmark dataset (10,000 × 14)
├── src/
│   ├── config.py                   # Central paths, column groups, physics limits
│   ├── data_loader.py              # Schema validation, label anomaly audit, stratified split
│   ├── features.py                 # PhysicsFeatureEngineer & EDA envelope plotter
│   ├── train.py                    # 5-fold OOF CV benchmark & imbalance ablation
│   ├── tune.py                     # Optuna TPE studies, sigmoid calibration, threshold sweep
│   ├── evaluate.py                 # Holdout evaluation, SHAP attribution, 300-dpi plots
│   └── export_web_model.py         # Serverless JSON tree + Platt calibration exporter
├── tests/
│   ├── test_phase_1.py             # Ingestion, split shapes, leakage & anomaly checks
│   ├── test_phase_2.py             # Physics equations & sklearn pipeline checks
│   ├── test_phase_3.py             # End-to-end CV benchmark assertions
│   ├── test_phase_4.py             # Artifact schema & calibrated probability checks
│   ├── test_phase_5.py             # Holdout KPI & SHAP sum-to-100% checks
│   └── test_phase_6.py             # Web assets, 5 UI windows & JS-vs-Python parity checks
├── artifacts/
│   ├── models/best_failure_model.joblib
│   ├── plots/                      # 5 publication-grade diagnostic figures
│   └── reports/                    # cv_benchmark.csv, tuning_summary.json, final_test_report.json
├── web/                            # GitHub Pages web app (index.html, styles.css, app.js, model_artifacts.json)
└── requirements.txt
```

---

## 🚀 Local Setup & Execution

### Prerequisites
- Python **3.11+** (recommended for prebuilt `catboost`, `xgboost`, `lightgbm`, and `shap` wheels)

### Run Locally (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. (Optional) Re-run full ML training, tuning, and evaluation pipeline
python -m src.train
python -m src.tune
python -m src.evaluate

# 4. Export serverless web model JSON into web/model_artifacts.json
python -m src.export_web_model

# 5. Run the verification test suite
python -m pytest -v

# 6. Preview the static web app locally
python -m http.server 8000 --directory web
```

Then open **`http://localhost:8000`** in your browser.

---

## 🌐 Deploying Live via GitHub Actions (GitHub Pages)

This repository includes [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml), which automatically verifies the ML artifacts, exports `web/model_artifacts.json`, runs Phase 6 JS-vs-Python parity checks, and deploys `web/` to GitHub Pages (while internal phase walkthroughs remain safely gitignored in `docs/`).

1. **Enable GitHub Actions as the Pages Source**:
   - Open your GitHub repository → **Settings** → **Pages**.
   - Under **Build and deployment → Source**, select **GitHub Actions** (not *Deploy from a branch*).
2. **Trigger Deployment**:
   - Push to `master` (or `main`), **or** go to **Actions → Build, Verify & Deploy GitHub Pages → Run workflow** (with optional `retrain_models` toggle).
3. **Access Your Live App**:
   - `https://abhi-shek-010.github.io/Industrial-Machine-Failure-Prediction/`
