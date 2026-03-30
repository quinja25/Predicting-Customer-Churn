#!/usr/bin/env python3
"""
train_v3.py  --  Feature-complete v3 (matches reference architecture)
Key upgrades vs v2:
  - 35 digit features (was 3)
  - 9 distribution features (was 3)
  - 19 ORIG_proba features including numeric bins (was 16)
  - XGB uses TE_mean + TE_stats (57+19) instead of OHE
  - NUM_AS_CAT columns (tenure/MC/TC as strings) → TE inside XGB loop
  - freq features reference = all_base (train+origin combined)
  - Hill climbing ensemble (replaces LogisticRegression)
  - Saves raw OOF/test .npy for future 4th-model blending
"""

import numpy as np
import pandas as pd
import os
import time
from itertools import combinations

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, TargetEncoder, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from scipy import sparse
from scipy.stats import rankdata

from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
import lightgbm as lgb

print("=" * 60)
print("train_v3.py  --  Feature-Complete Ensemble")
print("=" * 60)

os.makedirs('submissions', exist_ok=True)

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
X_train = train.copy()
X_test_raw = test.copy()
Y = train['Churn'].map({'Yes': 1, 'No': 0})
X_origin = origin.copy()
Y_origin = origin['Churn_binary'].copy()

for col in ['customerID', 'Churn', 'Churn_binary']:
    if col in X_origin.columns: X_origin.drop(col, axis=1, inplace=True)
for col in ['id', 'Churn']:
    if col in X_train.columns: X_train.drop(col, axis=1, inplace=True)
if 'id' in X_test_raw.columns: X_test_raw.drop('id', axis=1, inplace=True)

Y_all = pd.concat([Y, Y_origin], axis=0).reset_index(drop=True)
print(f"Y_all: {len(Y_all)} rows, churn rate={Y_all.mean():.3f}")

# ── Constants ─────────────────────────────────────────────────────────────
BASE_CAT_COLS = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService',
    'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
    'Contract', 'PaperlessBilling', 'PaymentMethod'
]
service_cols = ['PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
contract_map = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
NGRAM_CATS   = ['Contract', 'InternetService', 'PaymentMethod',
                'OnlineSecurity', 'TechSupport', 'PaperlessBilling']
TOP4_NGRAM   = NGRAM_CATS[:4]
N_FOLDS      = 5

# ══════════════════════════════════════════════════════════════════════════
# Step 2: Precompute Reference Distributions (from origin)
# ══════════════════════════════════════════════════════════════════════════
orig_churners_tc = np.sort(origin.loc[origin['Churn_binary'] == 1, 'TotalCharges'].dropna().values)
orig_nonchurn_tc = np.sort(origin.loc[origin['Churn_binary'] == 0, 'TotalCharges'].dropna().values)
orig_all_tc      = np.sort(origin['TotalCharges'].dropna().values)

QUANTILES   = [0.25, 0.50, 0.75]
churn_qs    = {q: float(np.quantile(orig_churners_tc, q)) for q in QUANTILES}
nonchurn_qs = {q: float(np.quantile(orig_nonchurn_tc, q)) for q in QUANTILES}
churn_tc_mean    = float(np.mean(orig_churners_tc))
churn_tc_std     = float(np.std(orig_churners_tc))
nonchurn_tc_mean = float(np.mean(orig_nonchurn_tc))
nonchurn_tc_std  = float(np.std(orig_nonchurn_tc))

IS_group_mc_means    = origin.groupby('InternetService')['MonthlyCharges'].mean().to_dict()
Contract_group_tc    = origin.groupby('Contract')['TotalCharges'].apply(
    lambda x: np.sort(x.dropna().values)).to_dict()
IS_group_tc          = origin.groupby('InternetService')['TotalCharges'].apply(
    lambda x: np.sort(x.dropna().values)).to_dict()

def pctrank_vs(values, reference_sorted):
    return (np.searchsorted(reference_sorted, values, side='right') / len(reference_sorted)).astype('float32')

# ══════════════════════════════════════════════════════════════════════════
# Step 3: ORIG_proba Maps (cats + numeric bins)
# ══════════════════════════════════════════════════════════════════════════
orig_proba_maps = {}
for col in BASE_CAT_COLS:
    if col in origin.columns:
        orig_proba_maps[col] = origin.groupby(col)['Churn_binary'].mean().to_dict()

# Numeric ORIG_proba: bin into 20 equal-width bins on origin
ORIG_NUM_COLS = ['tenure', 'MonthlyCharges', 'TotalCharges']
orig_num_bin_maps = {}
orig_num_bin_edges = {}
for col in ORIG_NUM_COLS:
    vals = origin[col].dropna()
    edges = np.linspace(vals.min(), vals.max(), 21)
    bin_labels = np.digitize(vals, edges[1:-1])  # 0..19
    temp = pd.DataFrame({'bin': bin_labels, 'churn': origin.loc[vals.index, 'Churn_binary']})
    rate_map = temp.groupby('bin')['churn'].mean().to_dict()
    orig_num_bin_edges[col] = edges
    orig_num_bin_maps[col]  = rate_map

# ══════════════════════════════════════════════════════════════════════════
# Step 4: Feature Engineering Functions
# ══════════════════════════════════════════════════════════════════════════

def add_arithmetic_features(df):
    df = df.copy()
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
    df['Charge_diff']            = df['TotalCharges'] - df['MonthlyCharges'] * df['tenure']
    df['avg_charge']             = df['TotalCharges'] / (df['tenure'] + 1)
    df['monthly_to_total_ratio'] = df['MonthlyCharges'] / (df['TotalCharges'] + 1)
    df['tenure_group']           = df['tenure'] // 12
    df['service_count']          = (df[service_cols] == 'Yes').sum(axis=1)
    df['is_new_customer']        = (df['tenure'] <= 6).astype(int)
    df['is_long_term']           = (df['tenure'] > 48).astype(int)
    df['has_internet']           = (df['InternetService'] != 'No').astype(int)
    df['has_phone']              = (df['PhoneService'] == 'Yes').astype(int)
    df['charges_per_service']    = df['MonthlyCharges'] / (df['service_count'] + 1)
    df['effective_tenure']       = (df['TotalCharges'] / df['MonthlyCharges'].replace(0, np.nan)).fillna(0)
    df['contract_ordinal']       = df['Contract'].map(contract_map).fillna(0)
    df['tenure_x_contract']      = df['tenure'] * df['contract_ordinal']
    return df

def add_freq_features(df, ref_df):
    df = df.copy()
    for col in ['tenure', 'MonthlyCharges', 'TotalCharges']:
        freq_map = ref_df[col].value_counts().to_dict()
        df[f'FREQ_{col}'] = df[col].map(freq_map).fillna(0).astype('float32')
    return df

def add_orig_proba_features(df, base_df):
    df = df.copy()
    for col, rate_map in orig_proba_maps.items():
        if col in base_df.columns:
            df[f'ORIG_proba_{col}'] = base_df[col].map(rate_map).fillna(0.5).astype('float32')
    for col in ORIG_NUM_COLS:
        if col in base_df.columns:
            edges = orig_num_bin_edges[col]
            rate_map = orig_num_bin_maps[col]
            bins = np.digitize(base_df[col].values, edges[1:-1])
            df[f'ORIG_proba_{col}'] = pd.Series(bins).map(rate_map).fillna(0.5).values.astype('float32')
    return df

def add_distribution_features(df):
    df = df.copy()
    tc = df['TotalCharges'].values.astype(float)
    mc = df['MonthlyCharges'].values.astype(float)
    # pctrank features
    df['pctrank_churner_TC']    = pctrank_vs(tc, orig_churners_tc)
    df['pctrank_nonchurner_TC'] = pctrank_vs(tc, orig_nonchurn_tc)
    df['pctrank_orig_TC']       = pctrank_vs(tc, orig_all_tc)
    df['pctrank_churn_gap_TC']  = (df['pctrank_churner_TC'] - df['pctrank_nonchurner_TC']).astype('float32')
    # zscore features
    df['zscore_churn_TC']       = ((tc - churn_tc_mean) / (churn_tc_std + 1e-9)).astype('float32')
    df['zscore_nonchurner_TC']  = ((tc - nonchurn_tc_mean) / (nonchurn_tc_std + 1e-9)).astype('float32')
    df['zscore_churn_gap_TC']   = (df['zscore_churn_TC'] - df['zscore_nonchurner_TC']).astype('float32')
    # residual IS_MC
    is_vals = df['InternetService'].values if 'InternetService' in df.columns else np.zeros(len(df))
    resid = np.array([mc[i] - IS_group_mc_means.get(is_vals[i], np.mean(list(IS_group_mc_means.values())))
                      for i in range(len(df))], dtype='float32')
    df['resid_IS_MC'] = resid
    # conditional pctrank within Contract group
    cond_pctrank_c  = np.zeros(len(df), dtype='float32')
    cond_pctrank_is = np.zeros(len(df), dtype='float32')
    if 'Contract' in df.columns:
        for grp, arr in Contract_group_tc.items():
            mask = df['Contract'].values == grp
            if mask.any() and len(arr) > 0:
                cond_pctrank_c[mask] = pctrank_vs(tc[mask], arr)
    if 'InternetService' in df.columns:
        for grp, arr in IS_group_tc.items():
            mask = df['InternetService'].values == grp
            if mask.any() and len(arr) > 0:
                cond_pctrank_is[mask] = pctrank_vs(tc[mask], arr)
    df['cond_pctrank_C_TC']  = cond_pctrank_c
    df['cond_pctrank_IS_TC'] = cond_pctrank_is
    return df

def add_quantile_dist_features(df):
    df = df.copy()
    tc = df['TotalCharges'].values.astype(float)
    for q in QUANTILES:
        qi = int(q * 100)
        df[f'dist_To_ch_q{qi}']   = np.abs(tc - churn_qs[q]).astype('float32')
        df[f'dist_To_nc_q{qi}']   = np.abs(tc - nonchurn_qs[q]).astype('float32')
        df[f'qdist_gap_q{qi}']    = (np.abs(tc - nonchurn_qs[q]) - np.abs(tc - churn_qs[q])).astype('float32')
    return df

def add_digit_features(df):
    df = df.copy()
    t  = df['tenure'].values.astype(float)
    mc = df['MonthlyCharges'].values.astype(float)
    tc = df['TotalCharges'].values.astype(float)
    # tenure (8 features)
    df['tenure_first_digit']  = (t // 10).astype('float32')
    df['tenure_last_digit']   = (t % 10).astype('float32')
    df['tenure_mod_6']        = (t % 6).astype('float32')
    df['tenure_mod_12']       = (t % 12).astype('float32')
    df['tenure_round_10']     = ((t // 10) * 10).astype('float32')
    df['tenure_dev_round_10'] = (t - (t // 10) * 10).astype('float32')
    df['tenure_sqrt']         = np.sqrt(t).astype('float32')
    df['tenure_log1p']        = np.log1p(t).astype('float32')
    # MonthlyCharges (13 features)
    mc_floor = np.floor(mc)
    df['mc_first_digit']   = (mc_floor // 10).astype('float32')
    df['mc_last_digit']    = (mc_floor % 10).astype('float32')
    df['mc_round_1']       = np.round(mc, 0).astype('float32')
    df['mc_round_5']       = (np.round(mc / 5) * 5).astype('float32')
    df['mc_round_10']      = (np.round(mc / 10) * 10).astype('float32')
    df['mc_frac']          = (mc - mc_floor).astype('float32')
    df['mc_dev_round_1']   = (mc - np.round(mc, 0)).astype('float32')
    df['mc_dev_round_5']   = (mc - np.round(mc / 5) * 5).astype('float32')
    df['mc_dev_round_10']  = (mc - np.round(mc / 10) * 10).astype('float32')
    df['mc_mod_10']        = (mc % 10).astype('float32')
    df['mc_mod_5']         = (mc % 5).astype('float32')
    df['mc_log1p']         = np.log1p(mc).astype('float32')
    df['mc_sqrt']          = np.sqrt(mc).astype('float32')
    # TotalCharges (14 features)
    tc_floor = np.floor(tc)
    df['tc_first_digit']    = (tc_floor // 1000).astype('float32')
    df['tc_second_digit']   = ((tc_floor // 100) % 10).astype('float32')
    df['tc_last_digit']     = (tc_floor % 10).astype('float32')
    df['tc_mod_10']         = (tc % 10).astype('float32')
    df['tc_mod_100']        = (tc % 100).astype('float32')
    df['tc_mod_1000']       = (tc % 1000).astype('float32')
    df['tc_round_10']       = (np.round(tc / 10) * 10).astype('float32')
    df['tc_round_100']      = (np.round(tc / 100) * 100).astype('float32')
    df['tc_frac']           = (tc - tc_floor).astype('float32')
    df['tc_dev_round_10']   = (tc - np.round(tc / 10) * 10).astype('float32')
    df['tc_dev_round_100']  = (tc - np.round(tc / 100) * 100).astype('float32')
    df['tc_log1p']          = np.log1p(tc).astype('float32')
    df['tc_sqrt']           = np.sqrt(tc).astype('float32')
    df['tc_cbrt']           = np.cbrt(tc).astype('float32')
    return df

# ══════════════════════════════════════════════════════════════════════════
# Step 5: Build all_base
# ══════════════════════════════════════════════════════════════════════════
all_base_raw = pd.concat([X_train, X_origin], axis=0).reset_index(drop=True)
all_base_raw['TotalCharges'] = pd.to_numeric(all_base_raw['TotalCharges'], errors='coerce').fillna(0)

print("Building all_base features...")
all_base = add_arithmetic_features(all_base_raw)
all_base = add_freq_features(all_base, all_base)          # freq ref = train+origin combined
all_base = add_orig_proba_features(all_base, all_base_raw)
all_base = add_distribution_features(all_base)
all_base = add_quantile_dist_features(all_base)
all_base = add_digit_features(all_base)

# NUM_AS_CAT columns (string versions for TE inside CV loop)
all_base['CAT_tenure']         = all_base['tenure'].astype(str)
all_base['CAT_MonthlyCharges'] = all_base['MonthlyCharges'].round(2).astype(str)
all_base['CAT_TotalCharges']   = all_base['TotalCharges'].round(0).astype(str)
NUM_AS_CAT_COLS = ['CAT_tenure', 'CAT_MonthlyCharges', 'CAT_TotalCharges']

# N-gram raw strings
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

# ══════════════════════════════════════════════════════════════════════════
# Step 6: Build Model-Specific DataFrames
# ══════════════════════════════════════════════════════════════════════════

# ── XGB: numeric only, no raw strings, no OHE — TE added inside CV loop ──
DROP_FOR_XGB = BASE_CAT_COLS + NUM_AS_CAT_COLS
all_xgb = all_base.drop(columns=[c for c in DROP_FOR_XGB if c in all_base.columns])
# Also drop any remaining object columns
all_xgb = all_xgb.select_dtypes(exclude='object').copy()
print(f"all_xgb base (before fold TE): {all_xgb.shape}")

# ── CatBoost: raw strings + ORIG_proba + distribution, no digit, no freq, no n-grams ──
DIGIT_COLS = [c for c in all_base.columns if any(c.startswith(p) for p in
              ['tenure_first','tenure_last','tenure_mod','tenure_round','tenure_dev','tenure_sqrt','tenure_log',
               'mc_','tc_'])]
FREQ_COLS  = [c for c in all_base.columns if c.startswith('FREQ_')]
DROP_FOR_CAT = DIGIT_COLS + FREQ_COLS + NUM_AS_CAT_COLS
all_cat = all_base.drop(columns=[c for c in DROP_FOR_CAT if c in all_base.columns]).copy()
CAT_FEAT_COLS = [c for c in all_cat.columns if pd.api.types.is_string_dtype(all_cat[c])]
print(f"all_cat: {all_cat.shape}  cat_features: {len(CAT_FEAT_COLS)}")

# ── LGB: label encoded + all numeric features ─────────────────────────────
all_lgb = all_base.drop(columns=[c for c in NUM_AS_CAT_COLS if c in all_base.columns]).copy()
LGB_CAT_COLS = [c for c in all_lgb.columns if pd.api.types.is_string_dtype(all_lgb[c])]
_le_maps = {}
for col in LGB_CAT_COLS:
    le = LabelEncoder()
    all_lgb[col] = le.fit_transform(all_lgb[col].astype(str))
    _le_maps[col] = le
print(f"all_lgb: {all_lgb.shape}  lgb_cat_cols: {len(LGB_CAT_COLS)}")

# ══════════════════════════════════════════════════════════════════════════
# Build test DataFrames
# ══════════════════════════════════════════════════════════════════════════
print("Building test features...")
Xt_raw = X_test_raw.copy()
Xt_raw['TotalCharges'] = pd.to_numeric(Xt_raw['TotalCharges'], errors='coerce').fillna(0)

Xt = add_arithmetic_features(Xt_raw)
Xt = add_freq_features(Xt, all_base_raw)          # freq ref = train+origin
Xt = add_orig_proba_features(Xt, Xt_raw)
Xt = add_distribution_features(Xt)
Xt = add_quantile_dist_features(Xt)
Xt = add_digit_features(Xt)
Xt['CAT_tenure']         = Xt['tenure'].astype(str)
Xt['CAT_MonthlyCharges'] = Xt['MonthlyCharges'].round(2).astype(str)
Xt['CAT_TotalCharges']   = Xt['TotalCharges'].round(0).astype(str)

# test n-grams
Xt_ngram_raw = Xt[NGRAM_CATS].copy().reset_index(drop=True)
for c1, c2 in combinations(NGRAM_CATS, 2):
    col = f"BG_{c1}_{c2}"
    Xt_ngram_raw[col] = (Xt[c1].astype(str) + "_" + Xt[c2].astype(str)).values
for c1, c2, c3 in combinations(TOP4_NGRAM, 3):
    col = f"TG_{c1}_{c2}_{c3}"
    Xt_ngram_raw[col] = (Xt[c1].astype(str) + "_" + Xt[c2].astype(str) + "_" + Xt[c3].astype(str)).values

# XGB test
Xt_xgb = Xt.drop(columns=[c for c in DROP_FOR_XGB if c in Xt.columns])
Xt_xgb = Xt_xgb.select_dtypes(exclude='object').copy()
for col in set(all_xgb.columns) - set(Xt_xgb.columns):
    Xt_xgb[col] = 0
Xt_xgb = Xt_xgb[[c for c in all_xgb.columns if c in Xt_xgb.columns]]
# Add any missing cols
for col in all_xgb.columns:
    if col not in Xt_xgb.columns:
        Xt_xgb[col] = 0
Xt_xgb = Xt_xgb[all_xgb.columns]
print(f"Xt_xgb base: {Xt_xgb.shape}")

# CatBoost test
Xt_cat = Xt.drop(columns=[c for c in DROP_FOR_CAT if c in Xt.columns]).copy()
for col in all_cat.columns:
    if col not in Xt_cat.columns:
        Xt_cat[col] = 0
Xt_cat = Xt_cat[all_cat.columns]
print(f"Xt_cat: {Xt_cat.shape}")

# LGB test
Xt_lgb = Xt.drop(columns=[c for c in NUM_AS_CAT_COLS if c in Xt.columns]).copy()
for col in LGB_CAT_COLS:
    le = _le_maps[col]
    known = set(le.classes_)
    Xt_lgb[col] = Xt_lgb[col].astype(str).apply(lambda x: x if x in known else le.classes_[0])
    Xt_lgb[col] = le.transform(Xt_lgb[col])
for col in all_lgb.columns:
    if col not in Xt_lgb.columns:
        Xt_lgb[col] = 0
Xt_lgb = Xt_lgb[all_lgb.columns]
print(f"Xt_lgb: {Xt_lgb.shape}")

print(f"\nShapes summary:")
print(f"  all_xgb={all_xgb.shape}  Xt_xgb={Xt_xgb.shape}")
print(f"  all_cat={all_cat.shape}  Xt_cat={Xt_cat.shape}")
print(f"  all_lgb={all_lgb.shape}  Xt_lgb={Xt_lgb.shape}")
print(f"  Y_all={Y_all.shape}")

# Precompute LGB test n-gram TE maps (full training data, once)
y_all_np   = Y_all.values.astype(float)
ng_all_ser = all_ngram_raw[NGRAM_COLS]
test_ng_std_map, test_ng_cnt_map = {}, {}
for col in NGRAM_COLS:
    grp = pd.Series(y_all_np).groupby(ng_all_ser[col].values)
    test_ng_std_map[col] = grp.std().to_dict()
    test_ng_cnt_map[col] = grp.count().to_dict()
global_std = float(np.std(y_all_np))
global_cnt = float(len(y_all_np) / max(ng_all_ser[NGRAM_COLS[0]].nunique(), 1))

# Also precompute OHE of BASE_CAT_COLS for Ridge stage (fit on all_base)
print("\nFitting OHE for Ridge stage...")
_ohe_ridge = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
_ohe_ridge.fit(all_base[BASE_CAT_COLS].astype(str))

# ══════════════════════════════════════════════════════════════════════════
# Step 7: XGB CV Loop (TE_mean + TE_stats + TE_ng_mean + Ridge -> XGB)
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(f"XGB Training  ({N_FOLDS}-fold  Ridge -> XGB)")
print("=" * 60)
t0 = time.time()

oof_xgb   = np.zeros(len(all_xgb))
preds_xgb = np.zeros(len(Xt_xgb))
xgb_aucs, ridge_aucs = [], []

skf_xgb = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

# Columns for TE: BASE_CAT_COLS + NUM_AS_CAT_COLS (stored in all_base)
TE_INPUT_COLS = BASE_CAT_COLS + NUM_AS_CAT_COLS

for fold, (tr_idx, val_idx) in enumerate(skf_xgb.split(all_xgb, Y_all)):
    X_tr  = all_xgb.iloc[tr_idx].copy()
    X_val = all_xgb.iloc[val_idx].copy()
    X_te  = Xt_xgb.copy()
    y_tr  = Y_all.iloc[tr_idx].values
    y_val = Y_all.iloc[val_idx].values

    # TE input strings from all_base (BASE_CAT_COLS + NUM_AS_CAT_COLS)
    te_tr_raw  = all_base.iloc[tr_idx][TE_INPUT_COLS].reset_index(drop=True)
    te_val_raw = all_base.iloc[val_idx][TE_INPUT_COLS].reset_index(drop=True)
    te_te_raw  = Xt[TE_INPUT_COLS].reset_index(drop=True)

    # TE_mean (19 cols)
    te_enc = TargetEncoder(cv=2, shuffle=True, smooth='auto', target_type='binary', random_state=42)
    enc_tr  = te_enc.fit_transform(te_tr_raw.astype(str),  y_tr)
    enc_val = te_enc.transform(te_val_raw.astype(str))
    enc_te  = te_enc.transform(te_te_raw.astype(str))
    for j, col in enumerate(TE_INPUT_COLS):
        X_tr[f'TE_mean_{col}']  = enc_tr[:, j].astype('float32')
        X_val[f'TE_mean_{col}'] = enc_val[:, j].astype('float32')
        X_te[f'TE_mean_{col}']  = enc_te[:, j].astype('float32')

    # TE_stats: std/min/max per col — computed from fold training data only (57 cols)
    for col in TE_INPUT_COLS:
        tr_col_vals  = te_tr_raw[col].values
        val_col_vals = te_val_raw[col].values
        te_col_vals  = te_te_raw[col].values
        grp_df = pd.DataFrame({'key': tr_col_vals, 'y': y_tr})
        for stat in ['std', 'min', 'max']:
            stat_map = grp_df.groupby('key')['y'].agg(stat).to_dict()
            if stat == 'std':
                global_s = float(np.std(y_tr))
            elif stat == 'min':
                global_s = float(np.min(y_tr))
            else:
                global_s = float(np.max(y_tr))
            X_tr[f'TE_{stat}_{col}']  = pd.Series(tr_col_vals).map(stat_map).fillna(global_s).values.astype('float32')
            X_val[f'TE_{stat}_{col}'] = pd.Series(val_col_vals).map(stat_map).fillna(global_s).values.astype('float32')
            X_te[f'TE_{stat}_{col}']  = pd.Series(te_col_vals).map(stat_map).fillna(global_s).values.astype('float32')

    # TE_ng_mean (19 n-gram cols)
    ng_tr  = all_ngram_raw.iloc[tr_idx][NGRAM_COLS].reset_index(drop=True)
    ng_val = all_ngram_raw.iloc[val_idx][NGRAM_COLS].reset_index(drop=True)
    ng_te  = Xt_ngram_raw[NGRAM_COLS].copy()

    te_ng = TargetEncoder(cv=2, shuffle=True, smooth='auto', target_type='binary', random_state=42)
    enc_ng_tr  = te_ng.fit_transform(ng_tr.astype(str),  y_tr)
    enc_ng_val = te_ng.transform(ng_val.astype(str))
    enc_ng_te  = te_ng.transform(ng_te.astype(str))
    for j, col in enumerate(NGRAM_COLS):
        X_tr[f'TE_ng_{col}']  = enc_ng_tr[:, j].astype('float32')
        X_val[f'TE_ng_{col}'] = enc_ng_val[:, j].astype('float32')
        X_te[f'TE_ng_{col}']  = enc_ng_te[:, j].astype('float32')

    # Ridge stage: StandardScaler(all numeric) + OHE(BASE_CAT_COLS)
    # Use X_tr numeric cols + BASE_CAT_COLS from all_base
    num_cols_tr = [c for c in X_tr.columns]   # X_tr is already all numeric at this point
    scaler = StandardScaler()
    Xn_tr  = scaler.fit_transform(X_tr.fillna(0).values)
    Xn_val = scaler.transform(X_val.fillna(0).values)
    Xn_te  = scaler.transform(X_te.fillna(0).values)

    base_tr_cats  = all_base.iloc[tr_idx][BASE_CAT_COLS].reset_index(drop=True).astype(str)
    base_val_cats = all_base.iloc[val_idx][BASE_CAT_COLS].reset_index(drop=True).astype(str)
    base_te_cats  = Xt[BASE_CAT_COLS].reset_index(drop=True).astype(str)

    Xc_tr  = _ohe_ridge.transform(base_tr_cats)
    Xc_val = _ohe_ridge.transform(base_val_cats)
    Xc_te  = _ohe_ridge.transform(base_te_cats)

    Xr_tr  = sparse.hstack([Xn_tr, Xc_tr]).tocsr()
    Xr_val = sparse.hstack([Xn_val, Xc_val]).tocsr()
    Xr_te  = sparse.hstack([Xn_te, Xc_te]).tocsr()

    ridge = Ridge(alpha=10.0, random_state=42)
    ridge.fit(Xr_tr, y_tr)
    r_tr  = np.clip(ridge.predict(Xr_tr),  0, 1).astype('float32')
    r_val = np.clip(ridge.predict(Xr_val), 0, 1).astype('float32')
    r_te  = np.clip(ridge.predict(Xr_te),  0, 1).astype('float32')
    r_auc = roc_auc_score(y_val, r_val)
    ridge_aucs.append(r_auc)

    X_tr['ridge_pred']  = r_tr
    X_val['ridge_pred'] = r_val
    X_te['ridge_pred']  = r_te

    model_xgb = XGBClassifier(
        n_estimators=8000, learning_rate=0.01,
        max_depth=5, subsample=0.81, colsample_bytree=0.32,
        min_child_weight=6, reg_alpha=3.5017, reg_lambda=1.2925, gamma=0.790,
        scale_pos_weight=3.5, early_stopping_rounds=150,
        eval_metric='auc', device='cuda',
        random_state=42, verbosity=0
    )
    model_xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    oof_xgb[val_idx] = model_xgb.predict_proba(X_val)[:, 1]
    preds_xgb += model_xgb.predict_proba(X_te)[:, 1] / N_FOLDS

    x_auc = roc_auc_score(y_val, oof_xgb[val_idx])
    xgb_aucs.append(x_auc)
    best_iter = model_xgb.best_iteration
    print(f"  Fold {fold+1}: Ridge={r_auc:.5f}  XGB={x_auc:.5f}  best_iter={best_iter}")

print(f"Ridge OOF AUC : {np.mean(ridge_aucs):.5f} +/- {np.std(ridge_aucs):.5f}")
print(f"XGB   OOF AUC : {roc_auc_score(Y_all, oof_xgb):.5f}")
print(f"Elapsed: {time.time()-t0:.0f}s")

# ══════════════════════════════════════════════════════════════════════════
# Step 8: CatBoost CV Loop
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

print(f"CAT OOF AUC : {roc_auc_score(Y_all, oof_cat):.5f}")
print(f"Elapsed: {time.time()-t0:.0f}s")

# ══════════════════════════════════════════════════════════════════════════
# Step 9: LightGBM CV Loop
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

    y_tr_s    = pd.Series(y_tr.astype(float))
    fold_gstd = float(y_tr_s.std())
    fold_gcnt = float(len(y_tr_s) / max(ng_tr[NGRAM_COLS[0]].nunique(), 1))

    for col in NGRAM_COLS:
        grp     = y_tr_s.groupby(ng_tr[col].values)
        std_map = grp.std().to_dict()
        cnt_map = grp.count().to_dict()
        for X_df, ng_df in [(X_tr, ng_tr), (X_val, ng_val), (X_te, ng_te)]:
            if X_df is X_te:
                _s = test_ng_std_map[col]; _c = test_ng_cnt_map[col]
                gstd = global_std; gcnt = global_cnt
            else:
                _s = std_map; _c = cnt_map
                gstd = fold_gstd; gcnt = fold_gcnt
            X_df[f'TE_std_{col}'] = ng_df[col].map(_s).fillna(gstd).values.astype('float32')
            X_df[f'TE_cnt_{col}'] = ng_df[col].map(_c).fillna(gcnt).values.astype('float32')

    model_lgb = LGBMClassifier(
        n_estimators=5000, learning_rate=0.02, num_leaves=63,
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

print(f"LGB OOF AUC : {roc_auc_score(Y_all, oof_lgb):.5f}")
print(f"Elapsed: {time.time()-t0:.0f}s")

# ══════════════════════════════════════════════════════════════════════════
# Save raw OOF/test predictions
# ══════════════════════════════════════════════════════════════════════════
np.save('submissions/oof_xgb.npy',  oof_xgb)
np.save('submissions/oof_cat.npy',  oof_cat)
np.save('submissions/oof_lgb.npy',  oof_lgb)
np.save('submissions/test_xgb.npy', preds_xgb)
np.save('submissions/test_cat.npy', preds_cat)
np.save('submissions/test_lgb.npy', preds_lgb)
print("\nSaved raw OOF/test .npy files to submissions/")

# ══════════════════════════════════════════════════════════════════════════
# Step 10: Hill Climbing Ensemble
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Hill Climbing Ensemble")
print("=" * 60)

print(f"XGB OOF AUC : {roc_auc_score(Y_all, oof_xgb):.5f}")
print(f"CAT OOF AUC : {roc_auc_score(Y_all, oof_cat):.5f}")
print(f"LGB OOF AUC : {roc_auc_score(Y_all, oof_lgb):.5f}")

oof_df = pd.DataFrame({'xgb': oof_xgb, 'cat': oof_cat, 'lgb': oof_lgb})
print("\nPairwise OOF correlations:")
print(oof_df.corr().round(4))

def rank01(x):
    r = rankdata(x, method='average')
    return (r - 1.0) / (len(r) - 1.0)

oof_preds  = {'xgb': oof_xgb,   'cat': oof_cat,   'lgb': oof_lgb}
test_preds = {'xgb': preds_xgb, 'cat': preds_cat, 'lgb': preds_lgb}

oof_ranks  = {k: rank01(v) for k, v in oof_preds.items()}
test_ranks = {k: rank01(v) for k, v in test_preds.items()}

# Start from best single model
best_name = max(oof_preds, key=lambda k: roc_auc_score(Y_all, oof_preds[k]))
blend_oof  = oof_ranks[best_name].copy()
blend_test = test_ranks[best_name].copy()
effective_weights = {best_name: 1.0}
prev_auc = roc_auc_score(Y_all, blend_oof)
print(f"\nStarting from best model: {best_name}  AUC={prev_auc:.5f}")

WEIGHTS    = np.arange(-0.5, 0.5 + 1e-9, 0.05)
TOL        = 1e-5
MAX_MODELS = 50

for iteration in range(MAX_MODELS):
    best_auc_iter = prev_auc
    best_step = None
    for name, ranks in oof_ranks.items():
        for w in WEIGHTS:
            if abs(w) < 1e-9:
                continue
            candidate = blend_oof + ranks * w
            auc = roc_auc_score(Y_all, candidate)
            if auc > best_auc_iter:
                best_auc_iter = auc
                best_step = (name, w)
    if best_step is None or (best_auc_iter - prev_auc) < TOL:
        print(f"  Converged at iteration {iteration}")
        break
    name, w = best_step
    blend_oof  = blend_oof  + oof_ranks[name]  * w
    blend_test = blend_test + test_ranks[name] * w
    effective_weights[name] = effective_weights.get(name, 0.0) + w
    prev_auc = best_auc_iter
    print(f"  Iter {iteration+1}: +{name} w={w:+.3f}  blend AUC={best_auc_iter:.5f}")

print(f"\nFinal blend OOF AUC : {roc_auc_score(Y_all, blend_oof):.5f}")
print(f"Effective weights   : {effective_weights}")

# Re-normalize final test predictions to [0, 1]
final_preds = rank01(blend_test)

# ══════════════════════════════════════════════════════════════════════════
# Step 11: Save Submission
# ══════════════════════════════════════════════════════════════════════════
output = pd.DataFrame({'id': test['id'], 'Churn': final_preds})
output.to_csv('submissions/submission_v3.csv', index=False)
print(f"\nsubmissions/submission_v3.csv saved  ({len(output)} rows)")
print(output.head())
print("\nDone!")
