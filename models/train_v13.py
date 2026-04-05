#!/usr/bin/env python3
"""
train_v13.py  --  Pseudo-labeling + Pairwise TE + Seed averaging (XGB×3, LGB×3) + v10 GNN

Changes vs v12:
  - Pseudo-labeling: load v12 blend submission, use top/bottom 5% as hard labels
    (prob >= 0.95 → label=1, prob <= 0.05 → label=0; ~25K extra training rows)
  - PL rows appended to each XGB/LGB training fold (never in validation)
  - TE, n-gram TE, Ridge all computed on augmented training set (PL rows included)
  - Pairwise TE (14 pairs) and seed averaging kept from v12
"""

import sys
sys.stdout.reconfigure(line_buffering=True)

import gc
import numpy as np
import pandas as pd
import os
import time
from itertools import combinations

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import (StandardScaler, LabelEncoder,
                                   TargetEncoder, OneHotEncoder)
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from scipy import sparse
from scipy.stats import rankdata

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import lightgbm as lgb

print("=" * 60, flush=True)
print("train_v13.py  --  Pseudo-labeling + Pairwise TE + Seed avg + v10 GNN", flush=True)
print("=" * 60, flush=True)

os.makedirs("submissions", exist_ok=True)

# ── Seed configs ───────────────────────────────────────────────────────────
SEEDS_XGB = [42, 123, 2024]
SEEDS_LGB = [100, 200, 300]
# Fold splits are FIXED across seeds so OOF indices align perfectly
XGB_FOLD_SEED = 42    # random_state for StratifiedKFold in XGB
LGB_FOLD_SEED = 100   # random_state for StratifiedKFold in LGB

N_XGB_FOLDS = 20
N_FOLDS     = 5

# ── Data loading ───────────────────────────────────────────────────────────
print("\nLoading data...", flush=True)
train  = pd.read_csv("data/train.csv")
test   = pd.read_csv("data/test.csv")
origin = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

origin["TotalCharges"] = pd.to_numeric(origin["TotalCharges"], errors="coerce")
origin["TotalCharges"] = origin["TotalCharges"].fillna(
    origin["MonthlyCharges"] * origin["tenure"]
)
origin["Churn_binary"] = origin["Churn"].map({"Yes": 1, "No": 0})

print(f"Train: {train.shape}  Test: {test.shape}  Origin: {origin.shape}", flush=True)

n_train = len(train)

X_train    = train.copy()
X_test_raw = test.copy()
Y          = train["Churn"].map({"Yes": 1, "No": 0})
X_origin   = origin.copy()
Y_origin   = origin["Churn_binary"].copy()

for col in ["customerID", "Churn", "Churn_binary"]:
    if col in X_origin.columns: X_origin.drop(col, axis=1, inplace=True)
for col in ["id", "Churn"]:
    if col in X_train.columns: X_train.drop(col, axis=1, inplace=True)
if "id" in X_test_raw.columns: X_test_raw.drop("id", axis=1, inplace=True)

Y_all = pd.concat([Y, Y_origin], axis=0).reset_index(drop=True)
y_train = Y.values  # (n_train,) — used for hill climbing AUC
print(f"Y_all: {len(Y_all)} rows, churn rate={Y_all.mean():.3f}", flush=True)

# ── Constants ──────────────────────────────────────────────────────────────
BASE_CAT_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
service_cols = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
NGRAM_CATS   = ["Contract", "InternetService", "PaymentMethod",
                "OnlineSecurity", "TechSupport", "PaperlessBilling"]
TOP4_NGRAM   = NGRAM_CATS[:4]
# New pairwise pairs: Contract/IS × cols NOT already in NGRAM_CATS
PAIR_EXTRA   = [
    ("Contract",       "SeniorCitizen"),
    ("Contract",       "Partner"),
    ("Contract",       "Dependents"),
    ("Contract",       "MultipleLines"),
    ("Contract",       "OnlineBackup"),
    ("Contract",       "DeviceProtection"),
    ("Contract",       "StreamingTV"),
    ("Contract",       "StreamingMovies"),
    ("InternetService","SeniorCitizen"),
    ("InternetService","OnlineBackup"),
    ("InternetService","DeviceProtection"),
    ("InternetService","StreamingTV"),
    ("InternetService","StreamingMovies"),
    ("InternetService","MultipleLines"),
]
NUM_AS_CAT_COLS  = ["CAT_tenure", "CAT_MonthlyCharges", "CAT_TotalCharges"]
DERIVED_CAT_COLS = ["CAT_tenure_group", "CAT_service_count"]

# Step 2: Precompute Reference Distributions (from origin)

print("\nPrecomputing origin statistics...", flush=True)

orig_churners_tc = np.sort(origin.loc[origin["Churn_binary"] == 1, "TotalCharges"].dropna().values)
orig_nonchurn_tc = np.sort(origin.loc[origin["Churn_binary"] == 0, "TotalCharges"].dropna().values)
orig_all_tc      = np.sort(origin["TotalCharges"].dropna().values)

QUANTILES    = [0.25, 0.50, 0.75]
churn_qs     = {q: float(np.quantile(orig_churners_tc, q)) for q in QUANTILES}
nonchurn_qs  = {q: float(np.quantile(orig_nonchurn_tc, q)) for q in QUANTILES}
churn_tc_mean    = float(np.mean(orig_churners_tc))
churn_tc_std     = float(np.std(orig_churners_tc))
nonchurn_tc_mean = float(np.mean(orig_nonchurn_tc))
nonchurn_tc_std  = float(np.std(orig_nonchurn_tc))

orig_churners_mc = np.sort(origin.loc[origin["Churn_binary"] == 1, "MonthlyCharges"].dropna().values)
orig_nonchurn_mc = np.sort(origin.loc[origin["Churn_binary"] == 0, "MonthlyCharges"].dropna().values)
orig_all_mc      = np.sort(origin["MonthlyCharges"].dropna().values)
churn_mc_mean    = float(np.mean(orig_churners_mc))
churn_mc_std     = float(np.std(orig_churners_mc))
nonchurn_mc_mean = float(np.mean(orig_nonchurn_mc))
nonchurn_mc_std  = float(np.std(orig_nonchurn_mc))

IS_group_mc_means   = origin.groupby("InternetService")["MonthlyCharges"].mean().to_dict()
Contract_group_tc   = origin.groupby("Contract")["TotalCharges"].apply(
    lambda x: np.sort(x.dropna().values)).to_dict()
IS_group_tc         = origin.groupby("InternetService")["TotalCharges"].apply(
    lambda x: np.sort(x.dropna().values)).to_dict()
Contract_group_mc   = origin.groupby("Contract")["MonthlyCharges"].apply(
    lambda x: np.sort(x.dropna().values)).to_dict()
IS_group_mc         = origin.groupby("InternetService")["MonthlyCharges"].apply(
    lambda x: np.sort(x.dropna().values)).to_dict()
IS_group_tc_means       = origin.groupby("InternetService")["TotalCharges"].mean().to_dict()
Contract_group_tc_means = origin.groupby("Contract")["TotalCharges"].mean().to_dict()
Contract_group_mc_means = origin.groupby("Contract")["MonthlyCharges"].mean().to_dict()

def pctrank_vs(values, reference_sorted):
    return (np.searchsorted(reference_sorted, values, side="right") / len(reference_sorted)).astype("float32")

# Step 3: ORIG_proba Maps

orig_proba_maps = {}
for col in BASE_CAT_COLS:
    if col in origin.columns:
        orig_proba_maps[col] = origin.groupby(col)["Churn_binary"].mean().to_dict()

ORIG_NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
orig_num_bin_maps  = {}
orig_num_bin_edges = {}
for col in ORIG_NUM_COLS:
    vals  = origin[col].dropna()
    edges = np.linspace(vals.min(), vals.max(), 21)
    bins  = np.digitize(vals, edges[1:-1])
    temp  = pd.DataFrame({"bin": bins, "churn": origin.loc[vals.index, "Churn_binary"]})
    orig_num_bin_edges[col] = edges
    orig_num_bin_maps[col]  = temp.groupby("bin")["churn"].mean().to_dict()

# Step 4: Feature Engineering Functions

def add_arithmetic_features(df):
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["Charge_diff"]            = df["TotalCharges"] - df["MonthlyCharges"] * df["tenure"]
    df["avg_charge"]             = df["TotalCharges"] / (df["tenure"] + 1)
    df["monthly_to_total_ratio"] = df["MonthlyCharges"] / (df["TotalCharges"] + 1)
    df["tenure_group"]           = df["tenure"] // 12
    df["service_count"]          = (df[service_cols] == "Yes").sum(axis=1)
    df["is_new_customer"]        = (df["tenure"] <= 6).astype(int)
    df["is_long_term"]           = (df["tenure"] > 48).astype(int)
    df["has_internet"]           = (df["InternetService"] != "No").astype(int)
    df["has_phone"]              = (df["PhoneService"] == "Yes").astype(int)
    df["charges_per_service"]    = df["MonthlyCharges"] / (df["service_count"] + 1)
    df["effective_tenure"]       = (df["TotalCharges"] / df["MonthlyCharges"].replace(0, np.nan)).fillna(0)
    df["contract_ordinal"]       = df["Contract"].map(contract_map).fillna(0)
    df["tenure_x_contract"]      = df["tenure"] * df["contract_ordinal"]
    return df

def add_freq_features(df, ref_df):
    df = df.copy()
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        freq_map = ref_df[col].value_counts().to_dict()
        df[f"FREQ_{col}"] = df[col].map(freq_map).fillna(0).astype("float32")
    return df

def add_orig_proba_features(df, base_df):
    df = df.copy()
    for col, rate_map in orig_proba_maps.items():
        if col in base_df.columns:
            df[f"ORIG_proba_{col}"] = base_df[col].map(rate_map).fillna(0.5).astype("float32")
    for col in ORIG_NUM_COLS:
        if col in base_df.columns:
            edges    = orig_num_bin_edges[col]
            rate_map = orig_num_bin_maps[col]
            bins     = np.digitize(base_df[col].values, edges[1:-1])
            df[f"ORIG_proba_{col}"] = pd.Series(bins).map(rate_map).fillna(0.5).values.astype("float32")
    return df

def add_distribution_features(df):
    df = df.copy()
    tc  = df["TotalCharges"].values.astype(float)
    mc  = df["MonthlyCharges"].values.astype(float)
    contract_vals = df["Contract"].values if "Contract" in df.columns else np.array([""] * len(df))
    is_vals       = df["InternetService"].values if "InternetService" in df.columns else np.array([""] * len(df))

    df["pctrank_churner_TC"]    = pctrank_vs(tc, orig_churners_tc)
    df["pctrank_nonchurner_TC"] = pctrank_vs(tc, orig_nonchurn_tc)
    df["pctrank_orig_TC"]       = pctrank_vs(tc, orig_all_tc)
    df["pctrank_churn_gap_TC"]  = (df["pctrank_churner_TC"] - df["pctrank_nonchurner_TC"]).astype("float32")
    df["zscore_churn_TC"]       = ((tc - churn_tc_mean)    / (churn_tc_std    + 1e-9)).astype("float32")
    df["zscore_nonchurner_TC"]  = ((tc - nonchurn_tc_mean) / (nonchurn_tc_std + 1e-9)).astype("float32")
    df["zscore_churn_gap_TC"]   = (df["zscore_churn_TC"] - df["zscore_nonchurner_TC"]).astype("float32")

    global_mc_mean = float(np.mean(list(IS_group_mc_means.values())))
    df["resid_IS_MC"] = np.array(
        [mc[i] - IS_group_mc_means.get(is_vals[i], global_mc_mean) for i in range(len(df))],
        dtype="float32"
    )

    cond_c_tc  = np.zeros(len(df), dtype="float32")
    cond_is_tc = np.zeros(len(df), dtype="float32")
    for grp, arr in Contract_group_tc.items():
        mask = contract_vals == grp
        if mask.any() and len(arr) > 0:
            cond_c_tc[mask] = pctrank_vs(tc[mask], arr)
    for grp, arr in IS_group_tc.items():
        mask = is_vals == grp
        if mask.any() and len(arr) > 0:
            cond_is_tc[mask] = pctrank_vs(tc[mask], arr)
    df["cond_pctrank_C_TC"]  = cond_c_tc
    df["cond_pctrank_IS_TC"] = cond_is_tc

    df["pctrank_churner_MC"]    = pctrank_vs(mc, orig_churners_mc)
    df["pctrank_nonchurner_MC"] = pctrank_vs(mc, orig_nonchurn_mc)
    df["pctrank_orig_MC"]       = pctrank_vs(mc, orig_all_mc)
    df["pctrank_churn_gap_MC"]  = (df["pctrank_churner_MC"] - df["pctrank_nonchurner_MC"]).astype("float32")
    df["zscore_churn_MC"]       = ((mc - churn_mc_mean)    / (churn_mc_std    + 1e-9)).astype("float32")
    df["zscore_nonchurner_MC"]  = ((mc - nonchurn_mc_mean) / (nonchurn_mc_std + 1e-9)).astype("float32")
    df["zscore_churn_gap_MC"]   = (df["zscore_churn_MC"] - df["zscore_nonchurner_MC"]).astype("float32")

    cond_c_mc  = np.zeros(len(df), dtype="float32")
    cond_is_mc = np.zeros(len(df), dtype="float32")
    for grp, arr in Contract_group_mc.items():
        mask = contract_vals == grp
        if mask.any() and len(arr) > 0:
            cond_c_mc[mask] = pctrank_vs(mc[mask], arr)
    for grp, arr in IS_group_mc.items():
        mask = is_vals == grp
        if mask.any() and len(arr) > 0:
            cond_is_mc[mask] = pctrank_vs(mc[mask], arr)
    df["cond_pctrank_Contract_MC"] = cond_c_mc
    df["cond_pctrank_IS_MC"]       = cond_is_mc

    global_is_tc_mean  = float(np.mean(list(IS_group_tc_means.values())))
    global_c_tc_mean   = float(np.mean(list(Contract_group_tc_means.values())))
    global_c_mc_mean   = float(np.mean(list(Contract_group_mc_means.values())))

    df["resid_IS_TC"]       = np.array(
        [tc[i] - IS_group_tc_means.get(is_vals[i], global_is_tc_mean) for i in range(len(df))],
        dtype="float32"
    )
    df["resid_Contract_TC"] = np.array(
        [tc[i] - Contract_group_tc_means.get(contract_vals[i], global_c_tc_mean) for i in range(len(df))],
        dtype="float32"
    )
    df["resid_Contract_MC"] = np.array(
        [mc[i] - Contract_group_mc_means.get(contract_vals[i], global_c_mc_mean) for i in range(len(df))],
        dtype="float32"
    )
    return df

def add_quantile_dist_features(df):
    df = df.copy()
    tc = df["TotalCharges"].values.astype(float)
    for q in QUANTILES:
        qi = int(q * 100)
        df[f"dist_To_ch_q{qi}"]  = np.abs(tc - churn_qs[q]).astype("float32")
        df[f"dist_To_nc_q{qi}"]  = np.abs(tc - nonchurn_qs[q]).astype("float32")
        df[f"qdist_gap_q{qi}"]   = (np.abs(tc - nonchurn_qs[q]) - np.abs(tc - churn_qs[q])).astype("float32")
    return df

def add_digit_features(df):
    df = df.copy()
    t  = df["tenure"].values.astype(float)
    mc = df["MonthlyCharges"].values.astype(float)
    tc = df["TotalCharges"].values.astype(float)
    mc_floor = np.floor(mc)
    tc_floor = np.floor(tc)
    df["tenure_first_digit"]  = (t // 10).astype("float32")
    df["tenure_last_digit"]   = (t % 10).astype("float32")
    df["tenure_mod_6"]        = (t % 6).astype("float32")
    df["tenure_mod_12"]       = (t % 12).astype("float32")
    df["tenure_round_10"]     = ((t // 10) * 10).astype("float32")
    df["tenure_dev_round_10"] = (t - (t // 10) * 10).astype("float32")
    df["tenure_sqrt"]         = np.sqrt(t).astype("float32")
    df["tenure_log1p"]        = np.log1p(t).astype("float32")
    df["mc_first_digit"]   = (mc_floor // 10).astype("float32")
    df["mc_last_digit"]    = (mc_floor % 10).astype("float32")
    df["mc_round_1"]       = np.round(mc, 0).astype("float32")
    df["mc_round_5"]       = (np.round(mc / 5) * 5).astype("float32")
    df["mc_round_10"]      = (np.round(mc / 10) * 10).astype("float32")
    df["mc_frac"]          = (mc - mc_floor).astype("float32")
    df["mc_dev_round_1"]   = (mc - np.round(mc, 0)).astype("float32")
    df["mc_dev_round_5"]   = (mc - np.round(mc / 5) * 5).astype("float32")
    df["mc_dev_round_10"]  = (mc - np.round(mc / 10) * 10).astype("float32")
    df["mc_mod_10"]        = (mc % 10).astype("float32")
    df["mc_mod_5"]         = (mc % 5).astype("float32")
    df["mc_log1p"]         = np.log1p(mc).astype("float32")
    df["mc_sqrt"]          = np.sqrt(mc).astype("float32")
    df["tc_first_digit"]    = (tc_floor // 1000).astype("float32")
    df["tc_second_digit"]   = ((tc_floor // 100) % 10).astype("float32")
    df["tc_last_digit"]     = (tc_floor % 10).astype("float32")
    df["tc_mod_10"]         = (tc % 10).astype("float32")
    df["tc_mod_100"]        = (tc % 100).astype("float32")
    df["tc_mod_1000"]       = (tc % 1000).astype("float32")
    df["tc_round_10"]       = (np.round(tc / 10) * 10).astype("float32")
    df["tc_round_100"]      = (np.round(tc / 100) * 100).astype("float32")
    df["tc_frac"]           = (tc - tc_floor).astype("float32")
    df["tc_dev_round_10"]   = (tc - np.round(tc / 10) * 10).astype("float32")
    df["tc_dev_round_100"]  = (tc - np.round(tc / 100) * 100).astype("float32")
    df["tc_log1p"]          = np.log1p(tc).astype("float32")
    df["tc_sqrt"]           = np.sqrt(tc).astype("float32")
    df["tc_cbrt"]           = np.cbrt(tc).astype("float32")
    return df

# Step 5: Build all_base

print("\nBuilding all_base (train + origin)...", flush=True)
all_base_raw = pd.concat([X_train, X_origin], axis=0).reset_index(drop=True)
all_base_raw["TotalCharges"] = pd.to_numeric(all_base_raw["TotalCharges"], errors="coerce").fillna(0)

all_base = add_arithmetic_features(all_base_raw)
all_base = add_freq_features(all_base, all_base)
all_base = add_orig_proba_features(all_base, all_base_raw)
all_base = add_distribution_features(all_base)
all_base = add_quantile_dist_features(all_base)
all_base = add_digit_features(all_base)

all_base["CAT_tenure"]         = all_base["tenure"].astype(str)
all_base["CAT_MonthlyCharges"] = all_base["MonthlyCharges"].round(2).astype(str)
all_base["CAT_TotalCharges"]   = all_base["TotalCharges"].round(0).astype(str)
all_base["CAT_tenure_group"]   = all_base["tenure_group"].astype(str)
all_base["CAT_service_count"]  = all_base["service_count"].astype(str)

TE_INPUT_COLS = BASE_CAT_COLS + NUM_AS_CAT_COLS + DERIVED_CAT_COLS   # 21 cols
# XGB TE uses only BASE_CAT + NUM_AS_CAT (19 cols) — match reference
TE_INPUT_COLS_XGB = BASE_CAT_COLS + NUM_AS_CAT_COLS

# N-gram raw strings
all_ngram_raw = all_base[NGRAM_CATS].copy().reset_index(drop=True)
BIGRAM_COLS, TRIGRAM_COLS = [], []
for c1, c2 in combinations(NGRAM_CATS, 2):
    col = f"BG_{c1}_{c2}"
    all_ngram_raw[col] = (all_base[c1].astype(str) + "_" + all_base[c2].astype(str)).values
    BIGRAM_COLS.append(col)
for c1, c2, c3 in combinations(TOP4_NGRAM, 3):
    col = f"TG_{c1}_{c2}_{c3}"
    all_ngram_raw[col] = (all_base[c1].astype(str) + "_" + all_base[c2].astype(str)
                          + "_" + all_base[c3].astype(str)).values
    TRIGRAM_COLS.append(col)
PAIR_EXTRA_COLS = []
for c1, c2 in PAIR_EXTRA:
    col = f"PE_{c1}_{c2}"
    all_ngram_raw[col] = (all_base[c1].astype(str) + "_" + all_base[c2].astype(str)).values
    PAIR_EXTRA_COLS.append(col)
NGRAM_COLS = BIGRAM_COLS + TRIGRAM_COLS + PAIR_EXTRA_COLS
print(f"N-gram cols: {len(BIGRAM_COLS)} bi-grams + {len(TRIGRAM_COLS)} tri-grams + {len(PAIR_EXTRA_COLS)} pair-extra = {len(NGRAM_COLS)} total", flush=True)

# Step 6: Build Model-Specific DataFrames

_DIST_XGB     = [c for c in all_base.columns if any(c.startswith(p) for p in
                 ["pctrank_", "zscore_", "resid_", "cond_pctrank_"])]
_QDIST_XGB    = [c for c in all_base.columns if any(c.startswith(p) for p in
                 ["dist_To_", "qdist_gap_"])]
_ORIGPROBA_XGB = [c for c in all_base.columns if c.startswith("ORIG_proba_")]
_FREQ_XGB     = [c for c in all_base.columns if c.startswith("FREQ_")]
DROP_FOR_XGB  = (BASE_CAT_COLS + NUM_AS_CAT_COLS + DERIVED_CAT_COLS
                 + _DIST_XGB + _QDIST_XGB + _ORIGPROBA_XGB + _FREQ_XGB)
all_xgb = all_base.drop(columns=[c for c in DROP_FOR_XGB if c in all_base.columns])
all_xgb = all_xgb.select_dtypes(exclude="object").copy()
print(f"all_xgb base (before fold TE): {all_xgb.shape}", flush=True)

DROP_FOR_LGB = NUM_AS_CAT_COLS + DERIVED_CAT_COLS
all_lgb = all_base.drop(columns=[c for c in DROP_FOR_LGB if c in all_base.columns]).copy()
LGB_CAT_COLS = [c for c in all_lgb.columns if pd.api.types.is_string_dtype(all_lgb[c])]
_le_maps = {}
for col in LGB_CAT_COLS:
    le = LabelEncoder()
    all_lgb[col] = le.fit_transform(all_lgb[col].astype(str))
    _le_maps[col] = le
print(f"all_lgb: {all_lgb.shape}  lgb_cat_cols: {len(LGB_CAT_COLS)}", flush=True)

# Build Test DataFrames

print("Building test features...", flush=True)
Xt_raw = X_test_raw.copy()
Xt_raw["TotalCharges"] = pd.to_numeric(Xt_raw["TotalCharges"], errors="coerce").fillna(0)

Xt = add_arithmetic_features(Xt_raw)
Xt = add_freq_features(Xt, all_base_raw)
Xt = add_orig_proba_features(Xt, Xt_raw)
Xt = add_distribution_features(Xt)
Xt = add_quantile_dist_features(Xt)
Xt = add_digit_features(Xt)
Xt["CAT_tenure"]         = Xt["tenure"].astype(str)
Xt["CAT_MonthlyCharges"] = Xt["MonthlyCharges"].round(2).astype(str)
Xt["CAT_TotalCharges"]   = Xt["TotalCharges"].round(0).astype(str)
Xt["CAT_tenure_group"]   = Xt["tenure_group"].astype(str)
Xt["CAT_service_count"]  = Xt["service_count"].astype(str)

Xt_ngram_raw = Xt[NGRAM_CATS].copy().reset_index(drop=True)
for c1, c2 in combinations(NGRAM_CATS, 2):
    col = f"BG_{c1}_{c2}"
    Xt_ngram_raw[col] = (Xt[c1].astype(str) + "_" + Xt[c2].astype(str)).values
for c1, c2, c3 in combinations(TOP4_NGRAM, 3):
    col = f"TG_{c1}_{c2}_{c3}"
    Xt_ngram_raw[col] = (Xt[c1].astype(str) + "_" + Xt[c2].astype(str)
                         + "_" + Xt[c3].astype(str)).values
for c1, c2 in PAIR_EXTRA:
    col = f"PE_{c1}_{c2}"
    Xt_ngram_raw[col] = (Xt[c1].astype(str) + "_" + Xt[c2].astype(str)).values

Xt_xgb = Xt.drop(columns=[c for c in DROP_FOR_XGB if c in Xt.columns])
Xt_xgb = Xt_xgb.select_dtypes(exclude="object").copy()
for col in all_xgb.columns:
    if col not in Xt_xgb.columns:
        Xt_xgb[col] = 0
Xt_xgb = Xt_xgb[all_xgb.columns]
print(f"Xt_xgb base: {Xt_xgb.shape}", flush=True)

Xt_lgb = Xt.drop(columns=[c for c in DROP_FOR_LGB if c in Xt.columns]).copy()
for col in LGB_CAT_COLS:
    le    = _le_maps[col]
    known = set(le.classes_)
    Xt_lgb[col] = Xt_lgb[col].astype(str).apply(lambda x: x if x in known else le.classes_[0])
    Xt_lgb[col] = le.transform(Xt_lgb[col])
for col in all_lgb.columns:
    if col not in Xt_lgb.columns:
        Xt_lgb[col] = 0
Xt_lgb = Xt_lgb[all_lgb.columns]
print(f"Xt_lgb: {Xt_lgb.shape}", flush=True)

# Precompute LGB test n-gram maps (full training data)
y_all_np   = Y_all.values.astype(float)
ng_all_ser = all_ngram_raw[NGRAM_COLS]
test_ng_std_map, test_ng_cnt_map = {}, {}
for col in NGRAM_COLS:
    grp = pd.Series(y_all_np).groupby(ng_all_ser[col].values)
    test_ng_std_map[col] = grp.std().to_dict()
    test_ng_cnt_map[col] = grp.count().to_dict()
global_std = float(np.std(y_all_np))
global_cnt = float(len(y_all_np) / max(ng_all_ser[NGRAM_COLS[0]].nunique(), 1))

# OHE for Ridge stage (fit on all_base)
print("\nFitting OHE for Ridge stage...", flush=True)
_ohe_ridge = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
_ohe_ridge.fit(all_base[BASE_CAT_COLS].astype(str))

# Pseudo-labeling: load v12 blend, pick top/bottom 5% as hard labels
# PL rows are appended to each training fold (never to validation)

print("\nSetting up pseudo-labels from submission_v12.csv...", flush=True)
_sub_v12  = pd.read_csv("submissions/submission_v12.csv")
_pl_proba = _sub_v12["Churn"].values
PL_HIGH, PL_LOW = 0.95, 0.05
_pl_mask  = (_pl_proba >= PL_HIGH) | (_pl_proba <= PL_LOW)
pl_y      = np.where(_pl_proba[_pl_mask] >= PL_HIGH, 1.0, 0.0).astype(float)
n_pl      = int(_pl_mask.sum())
print(f"  PL rows: {(_pl_proba >= PL_HIGH).sum()} high + {(_pl_proba <= PL_LOW).sum()} low = {n_pl} total", flush=True)

# Slice PL feature arrays from existing test arrays
pl_xgb_base = Xt_xgb[_pl_mask].reset_index(drop=True)
pl_lgb_base = Xt_lgb[_pl_mask].reset_index(drop=True)
pl_te_raw   = Xt[TE_INPUT_COLS_XGB][_pl_mask].reset_index(drop=True)
pl_cats     = Xt[BASE_CAT_COLS][_pl_mask].reset_index(drop=True)
pl_ngram    = Xt_ngram_raw[_pl_mask].reset_index(drop=True)

# Step 7: XGB — seed averaging (3 seeds × 20 folds)
# Fold splits are FIXED (random_state=42) across seeds for aligned OOF indices.
# Model seed, TE seed vary per iteration.

print("\n" + "=" * 60, flush=True)
print(f"XGB Training  ({N_XGB_FOLDS}-fold  x {len(SEEDS_XGB)} seeds = "
      f"{N_XGB_FOLDS * len(SEEDS_XGB)} models)", flush=True)
print("=" * 60, flush=True)

skf_xgb = StratifiedKFold(n_splits=N_XGB_FOLDS, shuffle=True, random_state=XGB_FOLD_SEED)

xgb_seed_oofs  = []
xgb_seed_tests = []
t_xgb_total = time.time()

for seed_idx, seed in enumerate(SEEDS_XGB):
    print(f"\n-- XGB seed {seed} ({seed_idx+1}/{len(SEEDS_XGB)}) --", flush=True)
    t_seed = time.time()

    oof_xgb_seed   = np.zeros(len(all_xgb))
    preds_xgb_seed = np.zeros(len(Xt_xgb))
    xgb_aucs = []

    for fold, (tr_idx, val_idx) in enumerate(skf_xgb.split(all_xgb, Y_all)):
        # Append PL rows to training (validation stays clean)
        X_tr  = pd.concat([all_xgb.iloc[tr_idx], pl_xgb_base], axis=0, ignore_index=True)
        X_val = all_xgb.iloc[val_idx].copy()
        X_te  = Xt_xgb.copy()
        y_tr  = np.concatenate([Y_all.iloc[tr_idx].values, pl_y])
        y_val = Y_all.iloc[val_idx].values

        te_tr_raw  = pd.concat([all_base.iloc[tr_idx][TE_INPUT_COLS_XGB].reset_index(drop=True), pl_te_raw], axis=0, ignore_index=True)
        te_val_raw = all_base.iloc[val_idx][TE_INPUT_COLS_XGB].reset_index(drop=True)
        te_te_raw  = Xt[TE_INPUT_COLS_XGB].reset_index(drop=True)

        t_fe = time.time()
        te_enc = TargetEncoder(cv=2, shuffle=True, smooth="auto",
                               target_type="binary", random_state=seed)
        enc_tr  = te_enc.fit_transform(te_tr_raw.astype(str), y_tr)
        enc_val = te_enc.transform(te_val_raw.astype(str))
        enc_te  = te_enc.transform(te_te_raw.astype(str))
        for j, col in enumerate(TE_INPUT_COLS_XGB):
            X_tr[f"TE_mean_{col}"]  = enc_tr[:, j].astype("float32")
            X_val[f"TE_mean_{col}"] = enc_val[:, j].astype("float32")
            X_te[f"TE_mean_{col}"]  = enc_te[:, j].astype("float32")

        for col in TE_INPUT_COLS_XGB:
            tr_col  = te_tr_raw[col].values
            val_col = te_val_raw[col].values
            te_col  = te_te_raw[col].values
            grp_df  = pd.DataFrame({"key": tr_col, "y": y_tr})
            for stat in ["std", "min", "max"]:
                stat_map = grp_df.groupby("key")["y"].agg(stat).to_dict()
                global_s = float(np.std(y_tr) if stat == "std" else
                                 (np.min(y_tr) if stat == "min" else np.max(y_tr)))
                X_tr[f"TE_{stat}_{col}"]  = pd.Series(tr_col).map(stat_map).fillna(global_s).values.astype("float32")
                X_val[f"TE_{stat}_{col}"] = pd.Series(val_col).map(stat_map).fillna(global_s).values.astype("float32")
                X_te[f"TE_{stat}_{col}"]  = pd.Series(te_col).map(stat_map).fillna(global_s).values.astype("float32")

        ng_tr  = pd.concat([all_ngram_raw.iloc[tr_idx][NGRAM_COLS].reset_index(drop=True), pl_ngram[NGRAM_COLS]], axis=0, ignore_index=True)
        ng_val = all_ngram_raw.iloc[val_idx][NGRAM_COLS].reset_index(drop=True)
        ng_te  = Xt_ngram_raw[NGRAM_COLS].copy()
        te_ng  = TargetEncoder(cv=2, shuffle=True, smooth="auto",
                               target_type="binary", random_state=seed)
        enc_ng_tr  = te_ng.fit_transform(ng_tr.astype(str), y_tr)
        enc_ng_val = te_ng.transform(ng_val.astype(str))
        enc_ng_te  = te_ng.transform(ng_te.astype(str))
        for j, col in enumerate(NGRAM_COLS):
            X_tr[f"TE_ng_{col}"]  = enc_ng_tr[:, j].astype("float32")
            X_val[f"TE_ng_{col}"] = enc_ng_val[:, j].astype("float32")
            X_te[f"TE_ng_{col}"]  = enc_ng_te[:, j].astype("float32")
        print(f"    TE done ({time.time()-t_fe:.0f}s)", flush=True)

        t_ridge = time.time()

        # Defragment DataFrames after many column insertions (avoids PerformanceWarning)
        X_tr  = X_tr.copy()
        X_val = X_val.copy()
        X_te  = X_te.copy()
        scaler = StandardScaler()
        Xn_tr  = scaler.fit_transform(X_tr.fillna(0).values)
        Xn_val = scaler.transform(X_val.fillna(0).values)
        Xn_te  = scaler.transform(X_te.fillna(0).values)

        base_tr_cats  = pd.concat([all_base.iloc[tr_idx][BASE_CAT_COLS].reset_index(drop=True), pl_cats], axis=0, ignore_index=True).astype(str)
        base_val_cats = all_base.iloc[val_idx][BASE_CAT_COLS].reset_index(drop=True).astype(str)
        base_te_cats  = Xt[BASE_CAT_COLS].reset_index(drop=True).astype(str)

        Xr_tr  = sparse.hstack([Xn_tr, _ohe_ridge.transform(base_tr_cats)]).tocsr()
        Xr_val = sparse.hstack([Xn_val, _ohe_ridge.transform(base_val_cats)]).tocsr()
        Xr_te  = sparse.hstack([Xn_te, _ohe_ridge.transform(base_te_cats)]).tocsr()

        ridge = Ridge(alpha=10.0, random_state=42)
        ridge.fit(Xr_tr, y_tr)
        X_tr["ridge_pred"]  = np.clip(ridge.predict(Xr_tr),  0, 1).astype("float32")
        X_val["ridge_pred"] = np.clip(ridge.predict(Xr_val), 0, 1).astype("float32")
        X_te["ridge_pred"]  = np.clip(ridge.predict(Xr_te),  0, 1).astype("float32")
        print(f"    Ridge done ({time.time()-t_ridge:.0f}s)", flush=True)

        t_xgb = time.time()
        model_xgb = XGBClassifier(
            n_estimators=50000, learning_rate=0.0063,
            max_depth=5, subsample=0.81, colsample_bytree=0.32,
            min_child_weight=6, reg_alpha=3.5017, reg_lambda=1.2925, gamma=0.790,
            early_stopping_rounds=500,
            eval_metric="auc", device="cuda",
            max_bin=64,
            random_state=seed, verbosity=0
        )
        model_xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        oof_xgb_seed[val_idx] = model_xgb.predict_proba(X_val)[:, 1]
        preds_xgb_seed       += model_xgb.predict_proba(X_te)[:, 1] / N_XGB_FOLDS

        x_auc = roc_auc_score(y_val, oof_xgb_seed[val_idx])
        xgb_aucs.append(x_auc)
        print(f"  Fold {fold+1}/{N_XGB_FOLDS}: XGB={x_auc:.5f}  best_iter={model_xgb.best_iteration}  ({time.time()-t_xgb:.0f}s)", flush=True)
        del model_xgb, Xr_tr, Xr_val, Xr_te, Xn_tr, Xn_val, Xn_te, X_tr, X_val, X_te
        gc.collect()

    seed_auc = roc_auc_score(Y_all, oof_xgb_seed)
    print(f"  Seed {seed} OOF AUC: {seed_auc:.5f}  ({time.time()-t_seed:.0f}s)", flush=True)
    xgb_seed_oofs.append(oof_xgb_seed)
    xgb_seed_tests.append(preds_xgb_seed)

oof_xgb_avg   = np.mean(xgb_seed_oofs, axis=0)
preds_xgb_avg = np.mean(xgb_seed_tests, axis=0)
print(f"\nXGB averaged OOF AUC: {roc_auc_score(Y_all, oof_xgb_avg):.5f}", flush=True)
print(f"XGB total time: {time.time()-t_xgb_total:.0f}s", flush=True)

# Step 8: LGB — seed averaging (3 seeds x 5 folds)
# Fold splits are FIXED (random_state=100) across seeds.

print("\n" + "=" * 60, flush=True)
print(f"LGB Training  ({N_FOLDS}-fold  x {len(SEEDS_LGB)} seeds = "
      f"{N_FOLDS * len(SEEDS_LGB)} models)", flush=True)
print("=" * 60, flush=True)

skf_lgb = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=LGB_FOLD_SEED)

lgb_seed_oofs  = []
lgb_seed_tests = []
t_lgb_total = time.time()

for seed_idx, seed in enumerate(SEEDS_LGB):
    print(f"\n-- LGB seed {seed} ({seed_idx+1}/{len(SEEDS_LGB)}) --", flush=True)
    t_seed = time.time()

    oof_lgb_seed   = np.zeros(len(all_lgb))
    preds_lgb_seed = np.zeros(len(Xt_lgb))
    lgb_aucs = []

    for fold, (tr_idx, val_idx) in enumerate(skf_lgb.split(all_lgb, Y_all)):
        # Append PL rows to training (validation stays clean)
        X_tr  = pd.concat([all_lgb.iloc[tr_idx], pl_lgb_base], axis=0, ignore_index=True)
        X_val = all_lgb.iloc[val_idx].copy()
        X_te  = Xt_lgb.copy()
        y_tr  = np.concatenate([Y_all.iloc[tr_idx].values, pl_y])
        y_val = Y_all.iloc[val_idx].values

        ng_tr  = pd.concat([all_ngram_raw.iloc[tr_idx][NGRAM_COLS].reset_index(drop=True), pl_ngram[NGRAM_COLS]], axis=0, ignore_index=True)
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
                X_df[f"TE_std_{col}"] = ng_df[col].map(_s).fillna(gstd).values.astype("float32")
                X_df[f"TE_cnt_{col}"] = ng_df[col].map(_c).fillna(gcnt).values.astype("float32")

        model_lgb = LGBMClassifier(
            n_estimators=15000, learning_rate=0.02, num_leaves=63,
            subsample=0.8, colsample_bytree=0.5, min_child_samples=50,
            extra_trees=True, path_smooth=0.5, class_weight="balanced",
            device="gpu", max_bin=63, random_state=seed, verbose=-1,
            metric="auc"
        )
        model_lgb.fit(
            X_tr, y_tr, eval_set=[(X_val, y_val)],
            categorical_feature=LGB_CAT_COLS,
            callbacks=[lgb.early_stopping(500, verbose=False), lgb.log_evaluation(500)]
        )
        oof_lgb_seed[val_idx] = model_lgb.predict_proba(X_val)[:, 1]
        preds_lgb_seed       += model_lgb.predict_proba(X_te)[:, 1] / N_FOLDS

        auc = roc_auc_score(y_val, oof_lgb_seed[val_idx])
        lgb_aucs.append(auc)
        print(f"  Fold {fold+1}: LGB AUC={auc:.5f}", flush=True)

    seed_auc = roc_auc_score(Y_all, oof_lgb_seed)
    print(f"  Seed {seed} OOF AUC: {seed_auc:.5f}  ({time.time()-t_seed:.0f}s)", flush=True)
    lgb_seed_oofs.append(oof_lgb_seed)
    lgb_seed_tests.append(preds_lgb_seed)

oof_lgb_avg   = np.mean(lgb_seed_oofs, axis=0)
preds_lgb_avg = np.mean(lgb_seed_tests, axis=0)
print(f"\nLGB averaged OOF AUC: {roc_auc_score(Y_all, oof_lgb_avg):.5f}", flush=True)
print(f"LGB total time: {time.time()-t_lgb_total:.0f}s", flush=True)


# Save averaged OOF/test arrays

np.save("submissions/oof_xgb_v13.npy",  oof_xgb_avg)
np.save("submissions/oof_lgb_v13.npy",  oof_lgb_avg)
np.save("submissions/test_xgb_v13.npy", preds_xgb_avg)
np.save("submissions/test_lgb_v13.npy", preds_lgb_avg)
print("\nSaved averaged XGB/LGB OOF/test to submissions/", flush=True)


# Step 9: Load CAT, MLP (v9) and GNN (v10)

print("\n" + "=" * 60, flush=True)
print("Loading CAT / MLP / GNN from saved files", flush=True)
print("=" * 60, flush=True)

LOAD_FILES = {
    "cat": ("submissions/oof_cat.npy",  "submissions/test_cat.npy"),
    "mlp": ("submissions/oof_mlp.npy",  "submissions/test_mlp.npy"),
    "gnn": ("submissions/oof_gnn.npy",  "submissions/test_gnn.npy"),
}

oof_preds  = {
    "xgb": oof_xgb_avg[:n_train],
    "lgb": oof_lgb_avg[:n_train],
}
test_preds = {
    "xgb": preds_xgb_avg,
    "lgb": preds_lgb_avg,
}

for name, (op, tp) in LOAD_FILES.items():
    if os.path.exists(op) and os.path.exists(tp):
        oof_arr  = np.load(op)
        test_arr = np.load(tp)
        oof_preds[name]  = oof_arr[:n_train]   # slice to train-only rows
        test_preds[name] = test_arr
        print(f"  Loaded {name}: oof={oof_preds[name].shape}  test={test_preds[name].shape}", flush=True)
    else:
        print(f"  WARNING: {name} files not found at {op} / {tp} -- skipping", flush=True)

print("\nIndividual OOF AUCs (train rows only):", flush=True)
for name, oof in oof_preds.items():
    print(f"  {name:>4s}: {roc_auc_score(y_train, oof):.5f}", flush=True)

names   = list(oof_preds.keys())
oof_mat = np.column_stack([oof_preds[n] for n in names])
print("\nPairwise OOF correlations:", flush=True)
print(pd.DataFrame(oof_mat, columns=names).corr().round(4), flush=True)

# Step 10: Hill Climbing Ensemble (convex formulation, same as v10)

print("\n" + "=" * 60, flush=True)
print("Hill Climbing Ensemble", flush=True)
print("=" * 60, flush=True)

def rank01(x):
    r = rankdata(x, method="average")
    return (r - 1.0) / (len(r) - 1.0)

oof_ranks  = {k: rank01(v) for k, v in oof_preds.items()}
test_ranks = {k: rank01(v) for k, v in test_preds.items()}

best_name  = max(oof_preds, key=lambda k: roc_auc_score(y_train, oof_preds[k]))
blend_oof  = oof_ranks[best_name].copy()
blend_test = test_ranks[best_name].copy()
best_auc   = roc_auc_score(y_train, blend_oof)
prev_auc   = best_auc
print(f"\nStarting from: {best_name}  AUC={best_auc:.5f}", flush=True)

WEIGHTS   = np.arange(-0.5, 0.5 + 1e-9, 0.01)
TOL       = 1e-5
MAX_ITERS = 100

for iteration in range(MAX_ITERS):
    best_step = None
    for name, ranks in oof_ranks.items():
        for w in WEIGHTS:
            if abs(w) < 1e-9:
                continue
            cand = blend_oof * (1.0 - w) + ranks * w
            auc  = roc_auc_score(y_train, cand)
            if auc > best_auc:
                best_auc  = auc
                best_step = (name, w)

    if best_step is None or (best_auc - prev_auc) < TOL:
        print(f"  Converged at iteration {iteration}", flush=True)
        break

    name, w    = best_step
    blend_oof  = blend_oof  * (1.0 - w) + oof_ranks[name]  * w
    blend_test = blend_test * (1.0 - w) + test_ranks[name] * w
    prev_auc   = best_auc
    print(f"  Iter {iteration+1:02d}: +{name} w={w:+.2f}  AUC={best_auc:.5f}", flush=True)

print(f"\nFinal blend OOF AUC : {roc_auc_score(y_train, blend_oof):.5f}", flush=True)

# Step 11: Save Submission

final_preds = rank01(blend_test)
submission  = pd.DataFrame({"id": test["id"], "Churn": final_preds})
submission.to_csv("submissions/submission_v13.csv", index=False)
print(f"\nsubmissions/submission_v13.csv saved  ({len(submission)} rows)", flush=True)
print(submission.head(), flush=True)
print("\nDone!", flush=True)
