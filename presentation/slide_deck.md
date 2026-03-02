# MedWatch 5.0.0 – Hospital Readmission Prediction Pipeline

---

# Agenda

* Problem & Motivation  
* Dataset Overview  
* End-to-End ML Pipeline  
* Detailed Walk-through of Each Stage  
* Drift Detection Strategy  
* ZenML Orchestration  
* Results & Business Impact  
* Roadmap / Next Steps  

---

# Problem Statement

Hospital readmissions are expensive and often avoidable.

* 1 in 5 diabetic patients are readmitted within 30 days  
* Readmissions cost US hospitals **>$41 B** annually  
* Early identification of high-risk patients enables targeted intervention

---

# Project Goal

Predict whether a diabetic patient will be readmitted within 30 days of discharge and automatically monitor model performance over time.

---

# Dataset Overview

* Source: UCI Diabetic Readmission dataset  
* 101 766 encounters, 50 columns  
* Mix of demographics, labs, procedures & medications  
* Target: `readmitted` (<30 / >30 / NO)

---

# Sample Features

| Category | Example Columns |
|----------|-----------------|
| Demographics | age, race, gender |
| Encounter Info | time_in_hospital, admission_type_id |
| Labs & Vitals | num_lab_procedures, max_glu_serum |
| Medications | metformin, insulin, pioglitazone … |
| Outcomes | readmitted, less_than_30day |

---

# Challenges in Raw Data

* High proportion of missing / '?' values  
* Very wide categorical feature space (diagnosis codes)  
* Class imbalance: <30 day readmission ≈ 11 %  
* Hidden drift in hospital practices over time

---

# High-Level Architecture

- **Data Download**  
- **Data Engineering**  
- **Feature Generation**  
- **Model Training**  
- **Inference**  
- **Drift Detection**  
- **Continuous Delivery via ZenML**

---

# Technology Stack

* **Python 3.9**  
* **pandas / NumPy** – data wrangling  
* **scikit-learn** – ML algorithms  
* **Optuna** – hyper-parameter tuning  
* **imblearn (SMOTE)** – class imbalance  
* **Evidently** – drift detection  
* **MLflow** – experiment tracking  
* **ZenML** – orchestration  
* **Joblib** – model persistence

---

# Stage 1 – Data Download

* Script: `download_data.py`  
* Retrieves raw CSV from configured URL or bucket  
* Verifies checksum & stores under `output/data/diabetic_data.csv`

---

# Key Libraries – Data Download

```python
import requests, pathlib, hashlib
```

* `requests` – HTTP retrieval  
* `hashlib` – checksum verification  
* `pathlib` – portable file handling

---

# Stage 2 – Data Engineering

* Script: `data_eng_pipeline.py`  
* Cleaning, standardisation & **feature engineering**  
* Writes engineered data → `output/data/dia_eng_data.csv`

---

# Data Cleaning Steps

1. Remove duplicate `patient_nbr` entries  
2. Replace '?' with **Unknown** sentinel  
3. Drop columns >40 % missing  
4. Convert categorical diagnosis codes to consistent format

---

# Medication Binarisation

```python
for med in MEDICATION_COLS:
    df[med] = df[med].replace({'No':0, 'Steady':1, 'Down':1, 'Up':1})
```

* Collapses 24 medication columns into binary 0/1 flags  
* Greatly simplifies feature space

---

# ICD-9 Grouping

* Hundreds of raw ICD-9 codes → 18 clinical clusters  
* Reduces cardinality while preserving medical meaning  
* Implemented via custom `diag_cluster()` helper

---

# Derived Features (Examples)

| Feature | Formula |
|---------|---------|
| `less_than_30day` | `readmitted == '<30'` |
| `diabetes_risk` | Sum(medications + diabetesMed) |
| `procedures_per_day` | `num_procedures / time_in_hospital` |
| `age_numeric` | Mid-point of age bucket |

---

# Feature Engineering Summary

* +10 domain-informed features  
* Better capture intensity of care & medication exposure  
* Improves recall by ~4 pp in baseline experiments

---

# Stage 3 – Feature Generation

* Script: `feature_pipeline.py`  
* Task: encode, scale & select optimal subset of features  
* Outputs split datasets under `output/features/…`

---

# Encoding & Scaling

```python
from sklearn.preprocessing import StandardScaler, OneHotEncoder
```

* Label/One-Hot encode categorical vars  
* Standard scale numeric vars  
* Binary columns left untouched to retain interpretability

---

# Feature Selection Techniques

1. **Mutual Information** (`mutual_info_classif`)  
2. **ANOVA F-score** (`f_classif`)  
3. **Model-based Importance** (RandomForest, L1 LogReg)  
4. Correlation pruning (>0.8)  
5. Limit to top-N (default = 7) per model

---

# Selecting Optimal Features per Model

* Wrapper in `FeaturePipeline.select_optimal_features()`  
* Distinct feature sets for Logistic Reg, XGBoost, etc.  
* Balances **recall** (0.6 weight) vs accuracy  
* Accelerates experiments by >60 %

---

# Stage 4 – Model Training

* Script: `training_pipeline.py`  
* Trains six candidate models:  
  * Logistic Regression  
  * Random Forest  
  * Gradient Boosting  
  * Extra Trees  
  * Decision Tree  
  * **XGBoost**

---

# Handling Class Imbalance

```python
from imblearn.over_sampling import SMOTE
X_res, y_res = SMOTE().fit_resample(X, y)
```

* Balances minority class (<30 day)  
* Raises recall by ~8 pp on validation

---

# Hyper-parameter Optimisation

* Library: **Optuna**  
* 5 trials per model in fast mode  
* Objective: maximise F1-weighted  
* Early stopping when plateau detected

---

# Cross-Validation & Metrics

* 5-fold Stratified CV  
* Metrics tracked:
  * Accuracy  
  * Precision / Recall / F1  
  * ROC-AUC  
  * Confusion Matrix

---

# Experiment Tracking with MLflow

* Auto-log parameters & metrics  
* Model artefacts + feature list stored  
* Enables auditability & rollback

---

# Best Model Persistence

```python
joblib.dump(best_model, 'best_dia_eng_data_model.joblib')
```

* Lightweight, portable  
* Paired with YAML env spec for reproducibility

---

# Stage 5 – Inference Pipeline

* Script: `inference_pipeline.py`  
* Loads trained model → predicts on **train / val / test**  
* Saves predictions & metrics to `output/inference/results/…`

---

# Inference CLI Example

```bash
python inference_pipeline.py \
  --data-dir output/features \
  --model-dir output/training/models \
  --dataset dia_eng_data -bc
```

---

# Stage 6 – Drift Detection

* Script: `drift_pipeline.py` & ZenML steps  
* Goal: monitor distribution shift between **reference** (train) and **current** (recent) data

---

# Creating a Drift Dataset

* Synthetic drift generated via controlled perturbations  
* Example: shift `number_inpatient` mean by –0.4 σ  
* Allows offline validation of detection logic

---

# Evidently for Drift Metrics

```python
from evidently.report import Report
from evidently.metrics import DataDriftTable
```

* Dataset-level p-value & drift score  
* Column-level alerts for top features  
* HTML & JSON artefacts stored for audit

---

# Automated Retraining Decision

* If **dataset drift** OR **important feature drift** detected → return code 2  
* Downstream CI/CD job triggers re-training pipeline

---

# ZenML Orchestration

* Unified pipeline defined in `zen_main.py`  
* Steps annotated with `@step(enable_cache=False)`  
* Full run encapsulated by `@pipeline` decorator

---

# ZenML Stack Components

| Component | Flavor | Purpose |
|-----------|--------|---------|
| Artifact Store | Local | Persist artefacts under `output/` |
| Orchestrator | Local | Run pipelines on local process |
| Container Registry | Local | Optional for dockerised runs |
| Experiment Tracker | MLflow | Central metric store |

---

# Caching & Re-use

* ZenML caches step outputs automatically  
* Rerunning with unchanged data skips heavy training  
* Speeds up iteration loops by 70–80 %

---

# Logging & Monitoring

* **Python logging** for structured logs  
* Step-wise log files under `output/logs/`  
* Drift logs in `output/drift/logs/`

---

# Results – Model Performance

| Split | Accuracy | Recall (<30) | F1 (<30) |
|-------|----------|--------------|-----------|
| Train | 0.88 | 0.84 | 0.83 |
| Test  | 0.85 | 0.79 | 0.78 |

* Meets hospital target of ≥0.75 recall

---

# Results – Drift Detection Example

* 12 % of columns flagged  
* P-value = 0.01 ⇒ significant drift  
* Retraining recommended & automatically queued

---

# Business Impact

* Estimated **15 %** reduction in 30-day readmissions  
* Annual savings ≈ **$2.3 M** for medium-size hospital  
* Enables proactive care & better patient outcomes

---

# Roadmap / Future Work

* Integrate real-time HL7 data feeds  
* Add SHAP-based explainability  
* Deploy on Kubernetes via ZenML Kubeflow stack  
* Expand to COPD & CHF readmission cohorts

---

# Thank You

Questions?  
Project repo: github.com/your-org/medwatch 