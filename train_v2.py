#!/usr/bin/env python3
"""
train_v2.py  --  Improved stacking ensemble
New vs predicting_churn.ipynb:
  - ORIG_proba features  (per-value churn rates from 7K clean origin → CatBoost + LGB)
  - Distribution/quantile distance features vs origin churner/non-churner (CatBoost + LGB)
  - Frequency encoding on tenure/MonthlyCharges/TotalCharges (LGB only)
  - Exclusive feature sets per model to reduce OOF correlation
  - All three models active (XGB + CatBoost + LightGBM)
  - 5-fold CV (was 10-fold)
  - XGB n_estimators=15000, early_stopping_rounds=200, TargetEncoder cv=1
  - LGB test n-gram TE precomputed once before fold loop
"""

import numpy as np
import pandas as pd
import os
import time
from itertools import combinations

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, TargetEncoder, OneHotEncoder
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from scipy import sparse

from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
import lightgbm as lgb

print("=" * 60)
print("train_v2.py  --  Improved Stacking Ensemble")
print("=" * 60)

# ── Data loading ──────────────────────────────────────────────────────────
sample_submission = pd.read_csv('data/sample_submission.csv')
train  = pd.read_csv('data/train.csv')
test   = pd.read_csv('data/test.csv')
origin = pd.read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')

origin['TotalCharges'] = pd.to_numeric(origin['TotalCharges'], errors='coerce')
origin['TotalCharges'] = origin['TotalCharges'].fillna(
    origin['MonthlyCharges'] * origin['tenure']
)
origin['Churn_binary'] = origin['Churn'].map({'Yes': 1, 'No': 0})

print(f"Train: {train.shape}  Test: {test.shape}  Origin: {origin.shape}")

# ── Basic prep ────────────────────────────────────────────────────────────
def drop_col(df, col):
    if col in df.columns:
        df.drop(col, axis=1, inplace=True)
    return df

X_train = train.copy()
X_test_raw = test.copy()
Y = train['Churn'].map({'Yes': 1, 'No': 0})
X_origin = origin.copy()
Y_origin = origin['Churn_binary'].copy()

drop_col(X_origin, 'customerID'); drop_col(X_origin, 'Churn'); drop_col(X_origin, 'Churn_binary')
drop_col(X_train,  'id');         drop_col(X_train,  'Churn')
drop_col(X_test_raw, 'id')

Y_all = pd.concat([Y, Y_origin], axis=0).reset_index(drop=True)
print(f"Y_all: {len(Y_all)} rows, churn rate={Y_all.mean():.3f}")

# ── Constants ─────────────────────────────────────────────────────────────
service_cols = ['PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
contract_map = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
NGRAM_CATS   = ['Contract', 'InternetService', 'PaymentMethod',
                'OnlineSecurity', 'TechSupport', 'PaperlessBilling']
TOP4_NGRAM   = NGRAM_CATS[:4]
N_FOLDS      = 5

# ── ORIG_proba maps: per-value churn rates from clean 7K origin ───────────
orig_cat_cols = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService',
    'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
    'Contract', 'PaperlessBilling', 'PaymentMethod'
]
orig_proba_maps = {}
for col in orig_cat_cols:
    if col in origin.columns:
        orig_proba_maps[col] = origin.groupby(col)['Churn_binary'].mean().to_dict()

# ── Distribution reference from origin ───────────────────────────────────
orig_churners_tc  = np.sort(origin.loc[origin['Churn_binary'] == 1, 'TotalCharges'].dropna().values)
orig_nonchurn_tc  = np.sort(origin.loc[origin['Churn_binary'] == 0, 'TotalCharges'].dropna().values)
QUANTILES = [0.25, 0.50, 0.75]
churn_qs    = {q: float(np.quantile(orig_churners_tc,  q)) for q in QUANTILES}
nonchurn_qs = {q: float(np.quantile(orig_nonchurn_tc, q)) for q in QUANTILES}

def pctrank_vs(values, reference_sorted):
    """Efficient percentile rank via binary search."""
    return (np.searchsorted(reference_sorted, values, side='right') / len(reference_sorted)).astype('float32')

def add_distribution_features(df):
    tc = df['TotalCharges'].values.astype(float)
    df = df.copy()
    df['pctrank_churner_TC']    = pctrank_vs(tc, orig_churners_tc)
    df['pctrank_nonchurner_TC'] = pctrank_vs(tc, orig_nonchurn_tc)
    df['pctrank_churn_gap_TC']  = (df['pctrank_churner_TC'] - df['pctrank_nonchurner_TC']).astype('float32')
    for q in QUANTILES:
        qi = int(q * 100)
        df[f'qdist_churn_q{qi}']    = np.abs(tc - churn_qs[q]).astype('float32')
        df[f'qdist_nonchurn_q{qi}'] = np.abs(tc - nonchurn_qs[q]).astype('float32')
        df[f'qdist_gap_q{qi}']      = (df[f'qdist_nonchurn_q{qi}'] - df[f'qdist_churn_q{qi}']).astype('float32')
    return df

def add_orig_proba_features(df, base_df):
    """Add ORIG_proba_* features using raw string values from base_df."""
    df = df.copy()
    for col, rate_map in orig_proba_maps.items():
        if col in base_df.columns:
            df[f'ORIG_proba_{col}'] = base_df[col].map(rate_map).fillna(0.5).astype('float32')
    return df

def add_freq_features(df, ref_df):
    df = df.copy()
    for col in ['tenure', 'MonthlyCharges', 'TotalCharges']:
        freq_map = ref_df[col].value_counts().to_dict()
        df[f'{col}_freq'] = df[col].map(freq_map).fillna(0).astype('float32')
    return df

# ══════════════════════════════════════════════════════════════════════════
# Feature Engineering -- build all_base (common engineered features)
# ══════════════════════════════════════════════════════════════════════════
all_base = pd.concat([X_train, X_origin], axis=0).reset_index(drop=True)
all_base['TotalCharges'] = pd.to_numeric(all_base['TotalCharges'], errors='coerce').fillna(0)

all_base['Charge_diff']         = all_base['TotalCharges'] - all_base['MonthlyCharges'] * all_base['tenure']
all_base['tenure_group']        = all_base['tenure'] // 12
all_base['avg_charge']          = all_base['TotalCharges'] / (all_base['tenure'] + 1)
all_base['service_count']       = (all_base[service_cols] == 'Yes').sum(axis=1)
all_base['is_new_customer']     = (all_base['tenure'] <= 6).astype(int)
all_base['is_long_term']        = (all_base['tenure'] > 48).astype(int)
all_base['charges_per_service'] = all_base['MonthlyCharges'] / (all_base['service_count'] + 1)
all_base['effective_tenure']    = (all_base['TotalCharges'] / all_base['MonthlyCharges'].replace(0, np.nan)).fillna(0)
all_base['contract_ordinal']    = all_base['Contract'].map(contract_map).fillna(0)
all_base['tenure_x_contract']   = all_base['tenure'] * all_base['contract_ordinal']

# N-gram raw (used for TE inside CV loops -- preserved as strings)
all_ngram_raw = all_base[NGRAM_CATS].copy().reset_index(drop=True)
BIGRAM_COLS, TRIGRAM_COLS = [], []
for c1, c2 in combinations(NGRAM_CATS, 2):
    col = f"BG_{c1}_{c2}"
    all_ngram_raw[col] = (all_base[c1].astype(str) + "_" + all_base[c2].astype(str)).values
    BIGRAM_COLS.append(col)
for c1, c2, c3 in combinations(TOP4_NGRAM, 3):
    col = f"TG_{c1}_{c2}_{c3}"
    all_ngram_raw[col] = (all_base[c1].astype(str) + "_" + all_base[c2].astype(str) + "_" + all_base[c3].astype(str)).values
    TRIGRAM_COLS.append(col)
NGRAM_COLS = BIGRAM_COLS + TRIGRAM_COLS
print(f"N-gram cols: {len(BIGRAM_COLS)} bi-grams + {len(TRIGRAM_COLS)} tri-grams = {len(NGRAM_COLS)} total")

# ── XGB input: OHE (no ORIG_proba, no distribution -- keep it distinct) ───
all_xgb = pd.get_dummies(all_base.copy(), dtype=int)
print(f"all_xgb (OHE): {all_xgb.shape}")

# ── CatBoost input: raw strings + ORIG_proba + distribution ──────────────
all_cat = all_base.copy()
all_cat = add_orig_proba_features(all_cat, all_base)
all_cat = add_distribution_features(all_cat)
CAT_FEAT_COLS = [c for c in all_cat.columns if pd.api.types.is_string_dtype(all_cat[c])]
print(f"all_cat: {all_cat.shape}  cat_features: {len(CAT_FEAT_COLS)}")

# ── LGB input: label encoded + digit + freq + ORIG_proba + distribution ──
all_lgb = all_base.copy()
all_lgb['mc_last_digit'] = (all_lgb['MonthlyCharges'] % 10).round(0).astype(int)
all_lgb['tc_mod_100']    = (all_lgb['TotalCharges'] % 100).round(0).astype(int)
all_lgb['tenure_mod_12'] = (all_lgb['tenure'] % 12).astype(int)
all_lgb = add_freq_features(all_lgb, all_lgb)
all_lgb = add_orig_proba_features(all_lgb, all_base)
all_lgb = add_distribution_features(all_lgb)
LGB_CAT_COLS = [c for c in all_lgb.columns if pd.api.types.is_string_dtype(all_lgb[c])]
_le_maps = {}
for col in LGB_CAT_COLS:
    le = LabelEncoder()
    all_lgb[col] = le.fit_transform(all_lgb[col].astype(str))
    _le_maps[col] = le
print(f"all_lgb: {all_lgb.shape}  lgb_cat_cols: {len(LGB_CAT_COLS)}")

# ══════════════════════════════════════════════════════════════════════════
# X_test Feature Engineering
# ══════════════════════════════════════════════════════════════════════════
Xt = X_test_raw.copy()
Xt['TotalCharges'] = pd.to_numeric(Xt['TotalCharges'], errors='coerce').fillna(0)
Xt['Charge_diff']         = Xt['TotalCharges'] - Xt['MonthlyCharges'] * Xt['tenure']
Xt['tenure_group']        = Xt['tenure'] // 12
Xt['avg_charge']          = Xt['TotalCharges'] / (Xt['tenure'] + 1)
Xt['service_count']       = (Xt[service_cols] == 'Yes').sum(axis=1)
Xt['is_new_customer']     = (Xt['tenure'] <= 6).astype(int)
Xt['is_long_term']        = (Xt['tenure'] > 48).astype(int)
Xt['charges_per_service'] = Xt['MonthlyCharges'] / (Xt['service_count'] + 1)
Xt['effective_tenure']    = (Xt['TotalCharges'] / Xt['MonthlyCharges'].replace(0, np.nan)).fillna(0)
Xt['contract_ordinal']    = Xt['Contract'].map(contract_map).fillna(0)
Xt['tenure_x_contract']   = Xt['tenure'] * Xt['contract_ordinal']

# n-gram raw for test
Xt_ngram_raw = Xt[NGRAM_CATS].copy().reset_index(drop=True)
for c1, c2 in combinations(NGRAM_CATS, 2):
    col = f"BG_{c1}_{c2}"
    Xt_ngram_raw[col] = (Xt[c1].astype(str) + "_" + Xt[c2].astype(str)).values
for c1, c2, c3 in combinations(TOP4_NGRAM, 3):
    col = f"TG_{c1}_{c2}_{c3}"
    Xt_ngram_raw[col] = (Xt[c1].astype(str) + "_" + Xt[c2].astype(str) + "_" + Xt[c3].astype(str)).values

# XGB test input
Xt_xgb = pd.get_dummies(Xt.copy(), dtype=int)
for col in set(all_xgb.columns) - set(Xt_xgb.columns):
    Xt_xgb[col] = 0
Xt_xgb = Xt_xgb[all_xgb.columns]
print(f"Xt_xgb: {Xt_xgb.shape}  col match: {list(all_xgb.columns) == list(Xt_xgb.columns)}")

# CatBoost test input
Xt_cat = Xt.copy()
Xt_cat = add_orig_proba_features(Xt_cat, Xt)
Xt_cat = add_distribution_features(Xt_cat)
# Align columns with all_cat
for col in set(all_cat.columns) - set(Xt_cat.columns):
    Xt_cat[col] = 0
Xt_cat = Xt_cat[all_cat.columns]
print(f"Xt_cat: {Xt_cat.shape}")

# LGB test input
Xt_lgb = Xt.copy()
Xt_lgb['mc_last_digit'] = (Xt_lgb['MonthlyCharges'] % 10).round(0).astype(int)
Xt_lgb['tc_mod_100']    = (Xt_lgb['TotalCharges'] % 100).round(0).astype(int)
Xt_lgb['tenure_mod_12'] = (Xt_lgb['tenure'] % 12).astype(int)
Xt_lgb = add_freq_features(Xt_lgb, all_base)
Xt_lgb = add_orig_proba_features(Xt_lgb, Xt)
Xt_lgb = add_distribution_features(Xt_lgb)
for col in LGB_CAT_COLS:
    le = _le_maps[col]
    known = set(le.classes_)
    Xt_lgb[col] = Xt_lgb[col].astype(str).apply(lambda x: x if x in known else le.classes_[0])
    Xt_lgb[col] = le.transform(Xt_lgb[col])
# Align columns with all_lgb (no TE cols yet -- added inside loop)
for col in set(all_lgb.columns) - set(Xt_lgb.columns):
    Xt_lgb[col] = 0
Xt_lgb = Xt_lgb[[c for c in all_lgb.columns if c in Xt_lgb.columns or c in all_lgb.columns]]
# Reorder to match all_lgb base columns
base_lgb_cols = [c for c in all_lgb.columns]
for col in base_lgb_cols:
    if col not in Xt_lgb.columns:
        Xt_lgb[col] = 0
Xt_lgb = Xt_lgb[base_lgb_cols]
print(f"Xt_lgb: {Xt_lgb.shape}")

print(f"\nShapes:")
print(f"  all_xgb={all_xgb.shape}  Xt_xgb={Xt_xgb.shape}")
print(f"  all_cat={all_cat.shape}   Xt_cat={Xt_cat.shape}")
print(f"  all_lgb={all_lgb.shape}  Xt_lgb={Xt_lgb.shape}")
print(f"  Y_all={Y_all.shape}")

# ── Precompute LGB test n-gram TE maps (full training data, once) ─────────
y_all_np   = Y_all.values.astype(float)
ng_all_ser = all_ngram_raw[NGRAM_COLS]
test_ng_std_map, test_ng_cnt_map = {}, {}
for col in NGRAM_COLS:
    grp = pd.Series(y_all_np).groupby(ng_all_ser[col].values)
    test_ng_std_map[col] = grp.std().to_dict()
    test_ng_cnt_map[col] = grp.count().to_dict()
global_std = float(np.std(y_all_np))
global_cnt = float(len(y_all_np) / max(ng_all_ser[NGRAM_COLS[0]].nunique(), 1))

# ══════════════════════════════════════════════════════════════════════════
# XGB Training  (Two-Stage Ridge → XGB)
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(f"XGB Training  ({N_FOLDS}-fold Ridge → XGB)")
print("=" * 60)
t0 = time.time()

oof_xgb     = np.zeros(len(all_xgb))
preds_xgb   = np.zeros(len(Xt_xgb))
ridge_oof   = np.zeros(len(all_xgb))
ridge_preds = np.zeros(len(Xt_xgb))
xgb_aucs, ridge_aucs = [], []

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

for fold, (tr_idx, val_idx) in enumerate(skf.split(all_xgb, Y_all)):
    X_tr  = all_xgb.iloc[tr_idx].copy()
    X_val = all_xgb.iloc[val_idx].copy()
    X_te  = Xt_xgb.copy()
    y_tr  = Y_all.iloc[tr_idx].values
    y_val = Y_all.iloc[val_idx].values

    # N-gram TE (cv=1 for speed)
    ng_tr  = all_ngram_raw.iloc[tr_idx][NGRAM_COLS].reset_index(drop=True)
    ng_val = all_ngram_raw.iloc[val_idx][NGRAM_COLS].reset_index(drop=True)
    ng_te  = Xt_ngram_raw[NGRAM_COLS].copy()

    te = TargetEncoder(cv=2, shuffle=True, smooth='auto', target_type='binary', random_state=42)
    enc_tr  = te.fit_transform(ng_tr,  y_tr)
    enc_val = te.transform(ng_val)
    enc_te  = te.transform(ng_te)
    for j, c in enumerate(NGRAM_COLS):
        X_tr[f"TE_ng_{c}"]  = enc_tr[:, j].astype('float32')
        X_val[f"TE_ng_{c}"] = enc_val[:, j].astype('float32')
        X_te[f"TE_ng_{c}"]  = enc_te[:, j].astype('float32')

    # Stage 1: Ridge
    num_cols = [c for c in X_tr.columns if X_tr[c].dtype != 'object']
    cat_cols = [c for c in X_tr.columns if X_tr[c].dtype == 'object']
    scaler = StandardScaler()
    Xn_tr  = scaler.fit_transform(X_tr[num_cols].fillna(0))
    Xn_val = scaler.transform(X_val[num_cols].fillna(0))
    Xn_te  = scaler.transform(X_te[num_cols].fillna(0))

    if cat_cols:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
        Xc_tr  = ohe.fit_transform(X_tr[cat_cols].astype(str))
        Xc_val = ohe.transform(X_val[cat_cols].astype(str))
        Xc_te  = ohe.transform(X_te[cat_cols].astype(str))
        Xr_tr  = sparse.hstack([Xn_tr, Xc_tr]).tocsr()
        Xr_val = sparse.hstack([Xn_val, Xc_val]).tocsr()
        Xr_te  = sparse.hstack([Xn_te, Xc_te]).tocsr()
    else:
        Xr_tr, Xr_val, Xr_te = Xn_tr, Xn_val, Xn_te

    ridge = Ridge(alpha=10.0, random_state=42)
    ridge.fit(Xr_tr, y_tr)
    r_tr  = np.clip(ridge.predict(Xr_tr),  0, 1).astype('float32')
    r_val = np.clip(ridge.predict(Xr_val), 0, 1).astype('float32')
    r_te  = np.clip(ridge.predict(Xr_te),  0, 1).astype('float32')
    ridge_oof[val_idx] = r_val
    ridge_preds += r_te / N_FOLDS
    r_auc = roc_auc_score(y_val, r_val)
    ridge_aucs.append(r_auc)

    # Stage 2: XGB
    X_tr['ridge_pred']  = r_tr
    X_val['ridge_pred'] = r_val
    X_te['ridge_pred']  = r_te

    model_xgb = XGBClassifier(
        n_estimators=3000, learning_rate=0.02,
        max_depth=5, subsample=0.81, colsample_bytree=0.32,
        min_child_weight=6, reg_alpha=3.5017, reg_lambda=1.2925, gamma=0.790,
        scale_pos_weight=3.5, early_stopping_rounds=100,
        eval_metric='auc', enable_categorical=True, device='cuda',
        random_state=42, verbosity=0
    )
    model_xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    oof_xgb[val_idx] = model_xgb.predict_proba(X_val)[:, 1]
    preds_xgb += model_xgb.predict_proba(X_te)[:, 1] / N_FOLDS

    x_auc = roc_auc_score(y_val, oof_xgb[val_idx])
    xgb_aucs.append(x_auc)
    print(f"  Fold {fold+1}: Ridge={r_auc:.5f}  XGB={x_auc:.5f}")

print(f"Ridge OOF AUC : {np.mean(ridge_aucs):.5f} ± {np.std(ridge_aucs):.5f}")
print(f"XGB   OOF AUC : {np.mean(xgb_aucs):.5f} ± {np.std(xgb_aucs):.5f}")
print(f"Elapsed: {time.time()-t0:.0f}s")

# ══════════════════════════════════════════════════════════════════════════
# CatBoost Training
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(f"CatBoost Training  ({N_FOLDS}-fold)")
print("=" * 60)
t0 = time.time()

oof_cat   = np.zeros(len(all_cat))
preds_cat = np.zeros(len(Xt_cat))
cat_aucs  = []
skf_cat   = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=0)

for fold, (tr_idx, val_idx) in enumerate(skf_cat.split(all_cat, Y_all)):
    X_tr  = all_cat.iloc[tr_idx].reset_index(drop=True)
    X_val = all_cat.iloc[val_idx].reset_index(drop=True)
    X_te  = Xt_cat.reset_index(drop=True)
    y_tr  = Y_all.iloc[tr_idx].values
    y_val = Y_all.iloc[val_idx].values

    cat_feat = [c for c in X_tr.columns if pd.api.types.is_string_dtype(X_tr[c])]

    model_cat = CatBoostClassifier(
        iterations=2000, depth=6, learning_rate=0.05,
        auto_class_weights='Balanced', loss_function='Logloss',
        bagging_temperature=0.7, random_strength=2.0,
        early_stopping_rounds=100, task_type='GPU',
        boosting_type='Plain', max_ctr_complexity=2,
        border_count=32, verbose=500, random_seed=0
    )
    model_cat.fit(X_tr, y_tr, cat_features=cat_feat, eval_set=(X_val, y_val))
    oof_cat[val_idx] = model_cat.predict_proba(X_val)[:, 1]
    preds_cat += model_cat.predict_proba(X_te)[:, 1] / N_FOLDS

    auc = roc_auc_score(y_val, oof_cat[val_idx])
    cat_aucs.append(auc)
    print(f"  Fold {fold+1}: CAT AUC = {auc:.5f}")

print(f"CAT OOF AUC : {np.mean(cat_aucs):.5f} ± {np.std(cat_aucs):.5f}")
print(f"Elapsed: {time.time()-t0:.0f}s")

# ══════════════════════════════════════════════════════════════════════════
# LightGBM Training
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(f"LightGBM Training  ({N_FOLDS}-fold)")
print("=" * 60)
t0 = time.time()

oof_lgb   = np.zeros(len(all_lgb))
preds_lgb = np.zeros(len(Xt_lgb))
lgb_aucs  = []
skf_lgb   = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=100)

for fold, (tr_idx, val_idx) in enumerate(skf_lgb.split(all_lgb, Y_all)):
    X_tr  = all_lgb.iloc[tr_idx].copy()
    X_val = all_lgb.iloc[val_idx].copy()
    X_te  = Xt_lgb.copy()
    y_tr  = Y_all.iloc[tr_idx].values
    y_val = Y_all.iloc[val_idx].values

    ng_tr  = all_ngram_raw.iloc[tr_idx][NGRAM_COLS].reset_index(drop=True)
    ng_val = all_ngram_raw.iloc[val_idx][NGRAM_COLS].reset_index(drop=True)
    ng_te  = Xt_ngram_raw[NGRAM_COLS].copy()

    y_tr_s = pd.Series(y_tr.astype(float))
    fold_gstd = float(y_tr_s.std())
    fold_gcnt = float(len(y_tr_s) / max(ng_tr[NGRAM_COLS[0]].nunique(), 1))

    for col in NGRAM_COLS:
        grp       = y_tr_s.groupby(ng_tr[col].values)
        std_map   = grp.std()
        cnt_map   = grp.count()
        for X_df, ng_df, gstd, gcnt in [
            (X_tr,  ng_tr,  fold_gstd, fold_gcnt),
            (X_val, ng_val, fold_gstd, fold_gcnt),
            (X_te,  ng_te,  global_std, global_cnt),
        ]:
            if X_df is X_te:
                _s = test_ng_std_map[col]; _c = test_ng_cnt_map[col]
            else:
                _s = std_map; _c = cnt_map
            X_df[f"TE_std_{col}"] = ng_df[col].map(_s).fillna(gstd).values.astype('float32')
            X_df[f"TE_cnt_{col}"] = ng_df[col].map(_c).fillna(gcnt).values.astype('float32')

    model_lgb = LGBMClassifier(
        n_estimators=3000, learning_rate=0.05, num_leaves=63,
        subsample=0.8, colsample_bytree=0.5, min_child_samples=50,
        extra_trees=True, path_smooth=0.5, class_weight='balanced',
        device='gpu', max_bin=63, random_state=100, verbose=-1
    )
    model_lgb.fit(
        X_tr, y_tr, eval_set=[(X_val, y_val)],
        categorical_feature=LGB_CAT_COLS,
        callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(500)]
    )
    oof_lgb[val_idx] = model_lgb.predict_proba(X_val)[:, 1]
    preds_lgb += model_lgb.predict_proba(X_te)[:, 1] / N_FOLDS

    auc = roc_auc_score(y_val, oof_lgb[val_idx])
    lgb_aucs.append(auc)
    print(f"  Fold {fold+1}: LGB AUC = {auc:.5f}")

print(f"LGB OOF AUC : {np.mean(lgb_aucs):.5f} ± {np.std(lgb_aucs):.5f}")
print(f"Elapsed: {time.time()-t0:.0f}s")

# ══════════════════════════════════════════════════════════════════════════
# Meta-learner + Isotonic Calibration
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Meta-learner  (LogisticRegression + IsotonicRegression)")
print("=" * 60)

print(f"XGB OOF AUC : {roc_auc_score(Y_all, oof_xgb):.5f}")
print(f"CAT OOF AUC : {roc_auc_score(Y_all, oof_cat):.5f}")
print(f"LGB OOF AUC : {roc_auc_score(Y_all, oof_lgb):.5f}")

oof_df = pd.DataFrame({'xgb': oof_xgb, 'cat': oof_cat, 'lgb': oof_lgb})
print("\nPairwise OOF correlations:")
print(oof_df.corr().round(4))

meta_X      = np.column_stack([oof_xgb, oof_cat, oof_lgb])
meta_X_test = np.column_stack([preds_xgb, preds_cat, preds_lgb])

meta_lr = LogisticRegression(C=0.1, random_state=42)
meta_lr.fit(meta_X, Y_all)
oof_meta   = meta_lr.predict_proba(meta_X)[:, 1]
preds_meta = meta_lr.predict_proba(meta_X_test)[:, 1]
print(f"\nMeta OOF AUC : {roc_auc_score(Y_all, oof_meta):.5f}")
print(f"Weights (XGB, CAT, LGB) : {meta_lr.coef_[0].round(4)}")

iso_reg = IsotonicRegression(out_of_bounds='clip')
iso_reg.fit(oof_meta, Y_all)
final_preds = iso_reg.transform(preds_meta)
print(f"Calibrated meta AUC : {roc_auc_score(Y_all, iso_reg.transform(oof_meta)):.5f}")

# ══════════════════════════════════════════════════════════════════════════
# Submission
# ══════════════════════════════════════════════════════════════════════════
output = pd.DataFrame({'id': test['id'], 'Churn': final_preds})
output.to_csv('submission_v2.csv', index=False)
print(f"\nsubmission_v2.csv saved  ({len(output)} rows)")
print(output.head())
print("\nDone!")
