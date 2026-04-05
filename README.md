# Predicting Customer Churn — Kaggle Playground Series S6E3
Competition link: https://www.kaggle.com/competitions/playground-series-s6e3

---

## Project Overview

This project solves a binary classification problem — predicting whether a telecom customer will churn — submitted to the **Kaggle Playground Series Season 6, Episode 3** competition.

Customer churn is one of the most costly problems for telecom businesses. Acquiring a new customer is typically 5–10× more expensive than retaining an existing one. A model that accurately identifies at-risk customers enables targeted retention campaigns, reducing revenue loss before it happens.

**Metric:** ROC-AUC — measures how well the model ranks churners above non-churners across all thresholds; ideal for imbalanced datasets where false negative and false positive costs differ.

This project goes beyond a single model. Through 13 iterative versions, it builds toward a 5-model ensemble combining **gradient boosting machines, a deep neural network, and a graph neural network**, achieving a leaderboard ROC-AUC of **0.91720**.

---

## Key Results / Highlights

| | |
|---|---|
| **Best Leaderboard Score** | 0.91720 ROC-AUC (v11) |
| **Best OOF Score** | 0.91866 ROC-AUC |
| **Reference Notebook** | 0.91927 ROC-AUC (single XGBoost) |
| **Models in Ensemble** | 5 (XGBoost, LightGBM, CatBoost, PyTorch MLP, GraphSAGE GNN) |
| **Total Models Trained** | 78 (60 XGB + 15 LGB + 1 CAT + 1 MLP + 1 GNN) |
| **Training Data** | 594,194 rows |
| **Biggest Single Gain** | +0.00109 from adding GraphSAGE GNN (v10) |

- Engineered **100+ features** across 7 feature families including distributional, digit-level, and n-gram target encodings
- Introduced a **KNN-based graph neural network** that treats similar customers as graph neighbours — a fundamentally different inductive bias from tree models
- Demonstrated that **model diversity matters more than model quality**: GNN (0.91553 standalone) contributed more to the blend than any individual GBDT improvement
- Discovered a **structural blend ceiling** at v11: further feature engineering and pseudo-labeling moved individual models but not the ensemble — only a new model type can break through

---

## Dataset

| File | Rows | Description |
|---|---|---|
| `train.csv` | 594,194 | Synthetic competition training data |
| `test.csv` | 254,655 | Unlabelled test set for submission |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | 7,043 | Original IBM Telco dataset used for distribution features |

**Features:** 16 categorical columns (e.g. Contract type, InternetService, PaymentMethod) and 3 numeric columns (tenure, MonthlyCharges, TotalCharges).
**Target:** `Churn` — binary label indicating whether a customer left within the last month. ~20% positive rate.

---

## EDA / Insights

Key patterns identified from the training data and the original IBM Telco dataset:

- **Class imbalance:** ~20% churn rate — handled via class-weight balancing across all models (`class_weight='balanced'` for LGB, `auto_class_weights='Balanced'` for CAT, StratifiedKFold throughout)
- **Contract type is the strongest predictor:** Month-to-month customers churn at a much higher rate than 1- or 2-year contract holders; contract type drives the largest single-feature AUC lift
- **Tenure inversely correlates with churn:** New customers (low tenure) are significantly more likely to churn; long-term customers are highly stable — captured via tenure groupings, `is_new_customer`, and `is_long_term` flags
- **MonthlyCharges positively correlates with churn:** Customers paying higher monthly rates are more likely to leave, especially on month-to-month contracts — the interaction between Contract and MonthlyCharges is one of the most predictive signals
- **Service features add signal:** Customers without OnlineSecurity, TechSupport, or OnlineBackup churn at higher rates — captured via `service_count` and ORIG_proba features mapped from the original IBM dataset
- **TotalCharges is largely redundant with tenure × MonthlyCharges** but contributes non-linearly through digit-level decompositions and percentile-rank features against churner/non-churner distributions
- **The original IBM dataset** (7,043 rows) provides reliable churn-rate priors used to construct 19 probability-mapped features (`ORIG_proba`) and distributional reference points

---

## Data Preprocessing

### Missing Values
No missing values in raw features. `TotalCharges` had blank strings for customers with `tenure=0` — coerced to `0.0`.

### Encoding
- **Target Encoding** (XGB): mean, std, min, max per categorical column using `sklearn.TargetEncoder` with `cv=2` to prevent leakage
- **N-gram String Encoding**: 15 bi-gram and 4 tri-gram combinations of categorical columns, target-encoded for mean (XGB, MLP) and std/count (LGB)
- **Label Encoding** (LGB): raw integer codes passed directly to LightGBM's native categorical handler
- **One-Hot Encoding**: used for Ridge meta-feature construction and GNN graph building

### Feature Scaling
- `StandardScaler` applied per fold inside cross-validation for MLP and GNN inputs
- GNN numeric features scaled by ×3.0 to balance with OHE categorical features in the KNN similarity space

### Feature Engineering
Over 100 engineered features grouped into seven families:

| Group | Count | Description |
|---|---|---|
| Arithmetic | 13 | Charge ratios, service counts, tenure groupings, contract ordinal |
| Frequency | 3 | Global frequency encoding of tenure, MonthlyCharges, TotalCharges |
| ORIG_proba | 19 | Churn rates from original IBM dataset mapped onto 16 cat + 3 binned numeric columns |
| Distribution | 9 | Percentile ranks and z-scores of TotalCharges vs churner/non-churner distributions; group residuals by Contract and InternetService |
| Quantile distance | 9 | Absolute distances to Q25/Q50/Q75 of churner and non-churner TotalCharges distributions |
| Digit features | 35 | Decompositions of tenure, MonthlyCharges, TotalCharges (integer/decimal parts, leading/trailing digits) |
| MC distribution | 8 | Same distributional features as above, applied to MonthlyCharges |

---

## Models

Five models are trained independently and combined via hill climbing ensemble.

### 1. XGBoost
- **Config:** 20-fold CV, seed-averaged across 3 seeds [42, 123, 2024] = 60 total models, GPU (`device='cuda'`)
- **Features:** Shared features + target encoding (mean/std/min/max) + n-gram TEs + Ridge meta-feature
- **Hyperparameters:** `lr=0.0063`, `max_depth=5`, `subsample=0.81`, `colsample_bytree=0.32`, `reg_alpha=3.5017`, `reg_lambda=1.2925`, `gamma=0.790`, `min_child_weight=6`

### 2. LightGBM
- **Config:** 5-fold CV, seed-averaged across 3 seeds [100, 200, 300] = 15 total models, GPU (`device='gpu'`)
- **Features:** Label-encoded categoricals + all numeric features + n-gram std/count TE per fold
- **Hyperparameters:** `num_leaves=63`, `lr=0.02`, `subsample=0.8`, `colsample_bytree=0.5`, `extra_trees=True`, `path_smooth=0.5`, `metric='auc'`

### 3. CatBoost
- **Config:** 5-fold CV, GPU (`task_type='GPU'`), `auto_class_weights='Balanced'`
- **Note:** Correlates 0.9936 with LGB — not selected by hill climbing

### 4. PyTorch MLP
- **Config:** 5-fold CV, CPU; 4 layers (512→512→256→128) with BatchNorm, Dropout(0.3), residual connections
- **Optimizer:** AdamW + CosineAnnealingLR; label smoothing ε=0.05; early stopping on val AUC
- **Features:** Own 104-feature set (separate from XGB to reduce correlation)

### 5. GraphSAGE GNN
- **Config:** 5-fold CV; KNN graph K=8 over 848,849 nodes (train+test); 2-layer SAGEConv with per-column categorical embeddings; AMP fp16
- **Graph features:** OHE(16 cats) + StandardScaler(3 nums)×3.0 for KNN; node inputs = 3 scaled numerics + 3 is_rare flags + 19 int-encoded cats
- **Why:** Treats similar customers as graph neighbours — captures neighbourhood churn effects that tabular models miss entirely

### Ensemble
Hill climbing on rank-normalised OOF predictions, convex formulation (`blend = blend*(1-w) + model*w`):

```
lgb: 1.0  →  + gnn: +0.32  →  + mlp: +0.28  →  + xgb: +0.10
```

CatBoost is never selected (0.9936 correlation with LGB). GNN contributes most because it has the lowest correlation to all other models (GNN-LGB: 0.9513 vs XGB-MLP: 0.9906).

---

## Version History & Key Insights

13 iterative versions, each with a clear hypothesis and measurable outcome.

| Version | Models | OOF AUC | Key Change |
|---|---|---|---|
| v1 | XGB | 0.91580 | Baseline: 10-fold, OHE, n-gram mean TE |
| v2 | XGB + CAT + LGB | 0.91630 | Added CatBoost and LightGBM; LogReg stacking |
| v3 | XGB + CAT + LGB | 0.91735 | Full feature set (digit/dist/freq/qdist); replaced LogReg with hill climbing |
| v4 | + sklearn MLP | 0.91745 | Added sklearn MLP as 4th model |
| v5 | + PyTorch MLP | 0.91753 | Replaced sklearn MLP with PyTorch MLP; added MC distribution features |
| v6 | XGB + CAT + LGB + MLP | 0.91756 | Scaled XGB to 20-fold; LGB to 15K iterations |
| v7 | XGB + CAT + LGB + MLP | 0.91752 | Fixed LGB metric from logloss → auc |
| v8 | XGB + CAT + LGB + MLP | 0.91752 | TE cv=2; removed DERIVED_CAT from XGB TE; no scale_pos_weight |
| v9 | XGB + CAT + LGB + MLP | 0.91754 | MLP given its own 104-feature set instead of copying XGB features |
| **v10** | **+ GNN (GraphSAGE)** | **0.91863** | **Added GNN as 5th model; biggest single jump** |
| **v11** | **Seed averaging** | **0.91866** | **XGB×3 seeds + LGB×3 seeds; LB 0.91720 (best)** |
| v12 | + Pairwise TE | 0.91866 | 14 pairwise target encodings; blend unchanged |
| v13 | + Pseudo-labeling | 0.91866 | 25,466 high-confidence test rows added; blend unchanged |

### What each version taught

- **v1→v2:** Adding CatBoost and LightGBM gave +0.00050 but LogReg stacking was too weak — hill climbing was a better ensemble method
- **v2→v3:** Rich feature engineering (+0.00105) drove more gain than adding models. The digit, distributional, and frequency features were the biggest contributors
- **v3→v4:** sklearn MLP only added +0.00010 — too shallow and slow to converge on this dataset
- **v4→v5:** Switching to PyTorch MLP with BatchNorm, residuals, cosine LR, and label smoothing added +0.00096 — architecture and regularisation matter significantly for neural nets on tabular data
- **v5→v6:** Scaling XGB to 20-fold added +0.00034. However, LGB with logloss early stopping caused a −0.00144 regression — the metric used for early stopping must match the evaluation metric
- **v6→v7:** Fixing LGB to `metric='auc'` recovered +0.00155 and fixed the early stopping regression
- **v7→v8:** Reducing TE cross-validation from 5 to 2 folds gave XGB +0.00042 by reducing leakage. Key finding: MLP using XGB's feature set created 0.9915 correlation — high correlation wastes an ensemble slot
- **v8→v9:** Giving MLP its own 104-feature set dropped correlation XGB-MLP from 0.9915 to 0.9906 and added +0.00015. Correlation remained high — a structural problem, not a feature problem
- **v9→v10:** Adding GraphSAGE GNN gave +0.00109 blend gain — the largest single improvement. GNN-LGB correlation was only 0.9513 vs XGB-MLP 0.9906, confirming that structural diversity (graph inductive bias) drives ensemble gain, not individual model accuracy
- **v10→v11:** Seed averaging added +0.00091 to individual XGB and LGB OOF AUCs, but blend only improved +0.00003. With 20-fold XGB already averaging most variance, seed averaging has diminishing returns for the blend
- **v11→v13:** Pairwise TE and pseudo-labeling both improved individual XGB OOF but neither moved the blend — **the blend hit a structural ceiling**. The 5 current models have exhausted their diversity budget

---

## Results

| Model | OOF ROC-AUC | Notes |
|---|---|---|
| XGBoost (60 models) | 0.91612 | 3 seeds × 20 folds |
| LightGBM (15 models) | 0.91777 | 3 seeds × 5 folds |
| CatBoost | 0.91638 | 5-fold CV |
| PyTorch MLP | 0.91712 | 5-fold CV |
| GraphSAGE GNN | 0.91553 | 5-fold CV |
| **5-Model Ensemble** | **0.91866** | Hill climbing blend |
| **Kaggle Leaderboard** | **0.91720** | Public LB (v11) |

---

## Business Impact

### What the model reveals
- **Month-to-month customers in their first 12 months** are the highest-risk segment — contract type and tenure are the dominant signals
- **Customers on high monthly charges without long-term contracts** show disproportionate churn — targeted discounts or loyalty offers for this group are likely high-ROI
- **Graph structure adds signal beyond individual features** — customers with similar service bundles and charges tend to churn together; the GNN captures this neighbourhood effect that standard models miss

### How this model can be deployed
1. **Monthly churn scoring:** Score all active customers; flag those above a probability threshold for the retention team
2. **Segment-level strategy:** Apply SHAP values to identify which features drive churn within each customer segment (high-value vs low-value, contract type)
3. **A/B testing:** Use model scores as targeting criterion for retention campaigns and measure lift vs a control group

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.14 |
| Data manipulation | pandas, numpy, scipy |
| Machine learning | scikit-learn, XGBoost, LightGBM, CatBoost |
| Deep learning | PyTorch, torch-geometric (GraphSAGE) |
| GPU acceleration | CUDA — `device='cuda'` (XGB), `device='gpu'` (LGB), `task_type='GPU'` (CAT) |
| Graph construction | faiss-cpu (KNN graph building) |

---

## Project Structure

```
predict-customer-churn/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Original IBM Telco dataset (tracked)
│   # train.csv, test.csv, knn_neighbors_k8.npy — gitignored (large files, download from Kaggle)
├── models/
│   ├── train_v11.py                          # Best — seed averaging + GNN ensemble (LB 0.91720)
│   ├── train_v12.py                          # Pairwise TE experiment
│   ├── train_v13.py                          # Pseudo-labeling experiment
│   ├── train_v10.py                          # GNN (GraphSAGE) — added 5th model
│   ├── train_v9.py                           # PyTorch MLP with own feature set
│   └── train_v2.py … train_v8.py            # Earlier iterative versions
├── notebooks/
│   ├── predicting_churn.ipynb                           # EDA and exploration
│   ├── s6e3-ridge-xgb-n-gram-0-91927-cv.ipynb          # Reference notebook (0.91927 CV)
│   └── gnn-starter-cv-0-9155-with-hill-climbing-demo.ipynb  # GNN reference
├── submissions/
│   └── submission_v11.csv                    # Best submission (LB 0.91720)
│   # oof_*.npy, test_*.npy — gitignored (large binary files)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Clone the repository
```bash
git clone https://github.com/ingongmopy/predict-customer-churn.git
cd predict-customer-churn
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add data
Download the competition files from [Kaggle](https://www.kaggle.com/competitions/playground-series-s6e3/data) and place them in `data/`:
```
data/train.csv
data/test.csv
data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

### 4. Run a specific version
Each training script is self-contained and can be run directly:
```bash
python models/train_v11.py   # best model — XGB + LGB seed averaging + GNN ensemble
python models/train_v10.py   # GNN (GraphSAGE) training
python models/train_v9.py    # XGB + LGB + CAT + PyTorch MLP
```

Output is saved to `submissions/` automatically (OOF `.npy` arrays + submission CSV).

### 5. Run the full pipeline from scratch
To retrain all 5 models in order:
```bash
python models/train_v9.py    # trains XGB, LGB, CAT, MLP → saves oof_*.npy
python models/train_v10.py   # trains GNN → saves oof_gnn.npy, test_gnn.npy
python models/train_v11.py   # seed-averages XGB/LGB, loads CAT/MLP/GNN → final ensemble
```

> **Requirements:** XGBoost and LightGBM require a CUDA-capable GPU. `train_v10.py` additionally requires `torch-geometric` and builds a KNN graph on first run (~5 min), cached to `data/knn_neighbors_k8.npy`.

---

## Future Improvements

- **Add a structurally diverse 6th model** — ExtraTrees/RandomForest (CPU-only, very low effort) or TabNet; the blend is at a structural ceiling and only a new model with lower correlation to the existing 5 can break through it
- **LGB-specific features** — LGB is the backbone at blend weight 1.0; increasing `num_leaves` or adding mean TE features specifically for LGB is the most likely path to moving the blend
- **Non-linear ensemble stacking** — replace greedy hill climbing with a GBDT meta-learner over OOF predictions to capture non-linear weight combinations (+0.0001–0.0003 expected)
- **Optuna hyperparameter search** — current hyperparameters were manually tuned; a Bayesian search over the XGB/LGB space may find better configurations
- **More n-gram feature combinations** — the reference notebook (0.91927) uses more n-gram TEs; exploring 4+ variable groupings, especially for LGB, is a low-effort path to improvement
