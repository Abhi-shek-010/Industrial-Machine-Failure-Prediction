# Industrial Machine Failure Prediction (AI4I 2020)

An end-to-end, leakage-free predictive maintenance ML system and serverless GitHub Pages web application built on the **AI4I 2020 Predictive Maintenance Dataset** (10,000 rows, 14 columns, 3.39% positive failure rate).

## Overview
- **Leakage-Free Ingestion**: Drops identifier columns (`UDI`, `Product ID`) and post-hoc failure subtype flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) from model features `X`, retaining subtypes separately for post-hoc error analysis.
- **Domain-Physics Feature Engineering**: Materializes `Temp_Diff_K`, `Power_W`, `Overstrain_Index`, `Strain_Ratio`, `Heat_Speed_Ratio`, and `High_Wear_Zone` inside scikit-learn pipelines.
- **Tuned & Calibrated Ensemble**: 40-trial Optuna TPE optimization for `RandomForestClassifier`, `XGBClassifier`, and `LGBMClassifier`, combined via `VotingClassifier(weights=[2, 1, 1])` and `CalibratedClassifierCV(method="sigmoid", cv=5)`.
- **Serverless Web App**: Exports normalized XGBoost decision trees + a 2-parameter Platt calibration bridge to `docs/model_artifacts.json` (`171.4 KB`) for 100% client-side inference in `docs/index.html`.

## Repository Structure

```text
Industrial-Machine-Failure-Prediction/
├── Dataset/ai4i+2020+predictive+maintenance+dataset/ai4i2020.csv
├── src/
│   ├── config.py             # Paths, constants, column groups, physics limits
│   ├── data_loader.py        # Schema validation, anomaly audit, stratified split
│   ├── features.py           # PhysicsFeatureEngineer & EDA physics envelope plot
│   ├── train.py              # 5-fold OOF CV benchmark & imbalance ablation
│   ├── tune.py               # Optuna studies, sigmoid calibration, threshold sweep
│   ├── evaluate.py           # Holdout evaluation, SHAP attribution, 300-dpi charts
│   └── export_web_model.py   # Serverless JSON tree + Platt calibration exporter
├── tests/
│   └── test_phase_1.py ... test_phase_6.py
├── artifacts/
│   ├── models/               # best_failure_model.joblib
│   ├── plots/                # 300-dpi PNG figures
│   └── reports/              # cv_benchmark.csv, tuning_summary.json, final_test_report.json
├── docs/
│   ├── index.html            # 5-window serverless predictive maintenance app
│   ├── styles.css
│   ├── app.js
│   ├── model_artifacts.json
│   └── phases/               # Phase walkthroughs & testing reports
└── requirements.txt
```

## Benchmark Summary

### Phase 3: 5-Fold Stratified OOF Cross-Validation (`n = 8,000`)

| Model | Track | Precision | Recall | F1 | PR-AUC | ROC-AUC | MCC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `RF_Physics` | Track B | 0.9780 | 0.8192 | 0.8916 | 0.8991 | 0.9760 | 0.8918 |
| `LGBM_Physics` | Track B | 0.9149 | 0.7934 | 0.8498 | 0.8843 | 0.9755 | 0.8472 |
| `XGB_Physics_SMOTENC` | Track C | 0.7255 | 0.8192 | 0.7695 | 0.8684 | 0.9729 | 0.7624 |
| `XGB_Physics_Weighted` | Track C | 0.8521 | 0.8081 | 0.8295 | 0.8617 | 0.9729 | 0.8240 |
| `XGB_Physics` | Track B | 0.8930 | 0.8007 | 0.8444 | 0.8476 | 0.9714 | 0.8405 |
| `RF_Raw` | Track A | 0.8743 | 0.5646 | 0.6861 | 0.7811 | 0.9664 | 0.6947 |
| `XGB_Raw` | Track A | 0.8122 | 0.6384 | 0.7149 | 0.7611 | 0.9666 | 0.7116 |
| `SVM_RBF_Raw` | Track A | 0.7640 | 0.4539 | 0.5694 | 0.6522 | 0.9488 | 0.5784 |
| `LogReg_Raw` | Track A | 0.7910 | 0.1956 | 0.3136 | 0.4621 | 0.8926 | 0.3846 |

### Phase 5: Holdout Test Set (`n = 2,000`, `68` Failures)

| Model | Threshold | Precision | Recall | F1 | PR-AUC | ROC-AUC | MCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Calibrated_Physics_Ensemble` | `0.49` (`τ_F1`) | **1.0000** | **0.8382** | **0.9120** | **0.9088** | **0.9804** | **0.9130** |
| `RF_Physics_Default` | `0.50` | 0.9649 | 0.8088 | 0.8800 | 0.8937 | 0.9813 | 0.8798 |
| `XGB_Physics_Default` | `0.50` | 0.9000 | 0.7941 | 0.8438 | 0.8754 | 0.9716 | 0.8404 |
| `XGB_Raw` | `0.50` | 0.8868 | 0.6912 | 0.7769 | 0.8156 | 0.9691 | 0.7764 |
| `RF_Raw` | `0.50` | 0.8776 | 0.6324 | 0.7350 | 0.8183 | 0.9684 | 0.7377 |
| `LogReg_Raw` | `0.50` | 0.6364 | 0.1029 | 0.1772 | 0.4241 | 0.8995 | 0.2472 |

- **Coupled Physics Recall (`HDF + PWF + OSF`)**: **57 / 57 (100.0%)**
- **`TWF` + `Tool wear >= 200` Advisory Rule**: Raises `TWF` recall from `10.0%` (`1/10`) to **`90.0%` (`9/10`)**

## Local Run Commands

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Run pipeline stages
python -m src.train
python -m src.tune
python -m src.evaluate
python -m src.export_web_model

# 4. Run full test suite
python -m pytest -v

# 5. Preview the static web app locally
python -m http.server 8000 --directory docs
```

## GitHub Pages Deployment
1. Push the repository (including `docs/`) to GitHub.
2. Open **Settings → Pages** in your GitHub repository.
3. Under **Build and deployment**, select **Deploy from a branch**.
4. Choose branch **`main`** and folder **`/docs`**, then click **Save**.
5. Access the live serverless app at `https://<username>.github.io/<repo-name>/`.
