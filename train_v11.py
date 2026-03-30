#!/usr/bin/env python3
"""
train_v11.py -- FT-Transformer as 6th ensemble model

Architecture : FTTransformer -- per-feature linear tokenizer + N transformer blocks (pre-LN)
               + CLS token head. Each feature is projected to a d_token-dim vector;
               self-attention learns which features to attend to for each prediction.

Features     : same 143-feature set as v9 MLP
               (103 base numeric + 21 TE_mean + 19 TE_ng per fold)

Training     : 5-fold StratifiedKFold(seed=999), AdamW(lr=1e-4), CosineAnnealingLR,
               label smoothing 0.05, patience=15, AMP fp16

Hill climbing: loads v10 oof_*.npy (xgb/cat/lgb/mlp/gnn), adds FT-Transformer for 6-model blend
               Convex formulation: blend = blend*(1-w) + model*w

Outputs:
  submissions/oof_ft.npy          FT-Transformer OOF (n_train+n_origin,)
  submissions/test_ft.npy         FT-Transformer test (n_test,)
  submissions/submission_v11.csv  6-model hill-climbing blend
"""

import gc
import math
import os
import sys
import time
from itertools import combinations

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, TargetEncoder

print("=" * 60, flush=True)
print("train_v11.py  --  FT-Transformer + 6-model hill climbing", flush=True)
print("=" * 60, flush=True)

os.makedirs("submissions", exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {DEVICE}", flush=True)
if DEVICE.type == "cuda":
    print(f"GPU    : {torch.cuda.get_device_name(0)}", flush=True)

# ── Column definitions (same as v9) ──────────────────────────────────────
BASE_CAT_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
service_cols = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]
contract_map  = {"Month-to-month": 0, "One year": 1, "Two year": 2}
BASE_NUMS     = ["tenure", "MonthlyCharges", "TotalCharges"]
NGRAM_CATS    = ["Contract", "InternetService", "PaymentMethod",
                 "OnlineSecurity", "TechSupport", "PaperlessBilling"]
TOP4_NGRAM    = NGRAM_CATS[:4]
NUM_AS_CAT    = ["CAT_tenure", "CAT_MonthlyCharges", "CAT_TotalCharges"]
DERIVED_CAT   = ["CAT_tenure_group", "CAT_service_count"]
TE_INPUT_COLS = BASE_CAT_COLS + NUM_AS_CAT + DERIVED_CAT        # 21 cols (MLP set)
DROP_FOR_FT   = BASE_CAT_COLS + NUM_AS_CAT + DERIVED_CAT        # same as MLP

# ── FT-Transformer hyperparameters ───────────────────────────────────────
D_TOKEN      = 128
N_HEADS      = 8
N_LAYERS     = 2       # 2 layers keeps attention activations ~1.4GB @ batch=4096 (fits 8GB)
D_FFN        = 256
ATTN_DROP    = 0.20
FFN_DROP     = 0.10
LR           = 1e-4
WEIGHT_DECAY = 1e-5
BATCH_SIZE   = 4096    # larger batches → fewer iterations → 4x faster than 1024
N_FOLDS      = 5
EPOCHS       = 100
PATIENCE     = 10
SMOOTH       = 0.05
USE_AMP      = (DEVICE.type == "cuda")

# ══════════════════════════════════════════════════════════════════════════
# Step 1: Data Loading
# ══════════════════════════════════════════════════════════════════════════
print("\nLoading data...", flush=True)
train  = pd.read_csv("data/train.csv")
test   = pd.read_csv("data/test.csv")
origin = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

origin["TotalCharges"] = pd.to_numeric(origin["TotalCharges"], errors="coerce")
origin["TotalCharges"] = origin["TotalCharges"].fillna(
    origin["MonthlyCharges"] * origin["tenure"]
)
origin["Churn_binary"] = origin["Churn"].map({"Yes": 1, "No": 0})

X_train  = train.drop(columns=["id", "Churn"], errors="ignore").copy()
X_test   = test.drop(columns=["id"], errors="ignore").copy()
X_origin = origin.drop(columns=["customerID", "Churn", "Churn_binary"],
                        errors="ignore").copy()

Y_train  = train["Churn"].map({"Yes": 1, "No": 0})
Y_origin = origin["Churn_binary"].copy()
Y_all    = pd.concat([Y_train, Y_origin], axis=0).reset_index(drop=True)

n_train  = len(train)
n_origin = len(origin)
n_test   = len(test)

for df in [X_train, X_test, X_origin]:
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

print(f"Train: {n_train}  Test: {n_test}  Origin: {n_origin}", flush=True)

# ══════════════════════════════════════════════════════════════════════════
# Step 2: Precompute Origin-Based Statistics
# ══════════════════════════════════════════════════════════════════════════
print("Precomputing origin statistics...", flush=True)

orig_churners_tc = np.sort(origin.loc[origin["Churn_binary"]==1, "TotalCharges"].dropna().values)
orig_nonchurn_tc = np.sort(origin.loc[origin["Churn_binary"]==0, "TotalCharges"].dropna().values)
orig_all_tc      = np.sort(origin["TotalCharges"].dropna().values)

QUANTILES    = [0.25, 0.50, 0.75]
churn_qs     = {q: float(np.quantile(orig_churners_tc, q)) for q in QUANTILES}
nonchurn_qs  = {q: float(np.quantile(orig_nonchurn_tc, q)) for q in QUANTILES}
churn_tc_mean    = float(np.mean(orig_churners_tc))
churn_tc_std     = float(np.std(orig_churners_tc))
nonchurn_tc_mean = float(np.mean(orig_nonchurn_tc))
nonchurn_tc_std  = float(np.std(orig_nonchurn_tc))

orig_churners_mc = np.sort(origin.loc[origin["Churn_binary"]==1, "MonthlyCharges"].dropna().values)
orig_nonchurn_mc = np.sort(origin.loc[origin["Churn_binary"]==0, "MonthlyCharges"].dropna().values)
orig_all_mc      = np.sort(origin["MonthlyCharges"].dropna().values)
churn_mc_mean    = float(np.mean(orig_churners_mc))
churn_mc_std     = float(np.std(orig_churners_mc))
nonchurn_mc_mean = float(np.mean(orig_nonchurn_mc))
nonchurn_mc_std  = float(np.std(orig_nonchurn_mc))

IS_group_mc_means       = origin.groupby("InternetService")["MonthlyCharges"].mean().to_dict()
IS_group_tc_means       = origin.groupby("InternetService")["TotalCharges"].mean().to_dict()
Contract_group_tc_means = origin.groupby("Contract")["TotalCharges"].mean().to_dict()
Contract_group_mc_means = origin.groupby("Contract")["MonthlyCharges"].mean().to_dict()
Contract_group_tc       = origin.groupby("Contract")["TotalCharges"].apply(
    lambda x: np.sort(x.dropna().values)).to_dict()
IS_group_tc             = origin.groupby("InternetService")["TotalCharges"].apply(
    lambda x: np.sort(x.dropna().values)).to_dict()
Contract_group_mc       = origin.groupby("Contract")["MonthlyCharges"].apply(
    lambda x: np.sort(x.dropna().values)).to_dict()
IS_group_mc             = origin.groupby("InternetService")["MonthlyCharges"].apply(
    lambda x: np.sort(x.dropna().values)).to_dict()

orig_proba_maps = {
    col: origin.groupby(col)["Churn_binary"].mean().to_dict()
    for col in BASE_CAT_COLS if col in origin.columns
}
orig_num_bin_edges, orig_num_bin_maps = {}, {}
for col in BASE_NUMS:
    vals  = origin[col].dropna()
    edges = np.linspace(vals.min(), vals.max(), 21)
    bins  = np.digitize(vals, edges[1:-1])
    temp  = pd.DataFrame({"bin": bins, "churn": origin.loc[vals.index, "Churn_binary"]})
    orig_num_bin_edges[col] = edges
    orig_num_bin_maps[col]  = temp.groupby("bin")["churn"].mean().to_dict()


def pctrank_vs(values, reference_sorted):
    return (np.searchsorted(reference_sorted, values, side="right") / len(reference_sorted)).astype("float32")

# ══════════════════════════════════════════════════════════════════════════
# Step 3: Feature Engineering Functions (identical to v9)
# ══════════════════════════════════════════════════════════════════════════

def add_arithmetic_features(df):
    df = df.copy()
    df["TotalCharges"]           = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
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
    for col in BASE_NUMS:
        freq_map = ref_df[col].value_counts().to_dict()
        df[f"FREQ_{col}"] = df[col].map(freq_map).fillna(0).astype("float32")
    return df


def add_orig_proba_features(df, base_df):
    df = df.copy()
    for col, rate_map in orig_proba_maps.items():
        if col in base_df.columns:
            df[f"ORIG_proba_{col}"] = base_df[col].map(rate_map).fillna(0.5).astype("float32")
    for col in BASE_NUMS:
        if col in base_df.columns:
            edges    = orig_num_bin_edges[col]
            rate_map = orig_num_bin_maps[col]
            bins     = np.digitize(base_df[col].values, edges[1:-1])
            df[f"ORIG_proba_{col}"] = pd.Series(bins).map(rate_map).fillna(0.5).values.astype("float32")
    return df


def add_distribution_features(df):
    df = df.copy()
    tc = df["TotalCharges"].values.astype(float)
    mc = df["MonthlyCharges"].values.astype(float)
    contract_vals = df["Contract"].values if "Contract" in df.columns else np.array([""]*len(df))
    is_vals       = df["InternetService"].values if "InternetService" in df.columns else np.array([""]*len(df))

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

    global_is_tc_mean = float(np.mean(list(IS_group_tc_means.values())))
    global_c_tc_mean  = float(np.mean(list(Contract_group_tc_means.values())))
    global_c_mc_mean  = float(np.mean(list(Contract_group_mc_means.values())))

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
        df[f"dist_To_ch_q{qi}"] = np.abs(tc - churn_qs[q]).astype("float32")
        df[f"dist_To_nc_q{qi}"] = np.abs(tc - nonchurn_qs[q]).astype("float32")
        df[f"qdist_gap_q{qi}"]  = (np.abs(tc - nonchurn_qs[q]) - np.abs(tc - churn_qs[q])).astype("float32")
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
    df["mc_first_digit"]      = (mc_floor // 10).astype("float32")
    df["mc_last_digit"]       = (mc_floor % 10).astype("float32")
    df["mc_round_1"]          = np.round(mc, 0).astype("float32")
    df["mc_round_5"]          = (np.round(mc / 5) * 5).astype("float32")
    df["mc_round_10"]         = (np.round(mc / 10) * 10).astype("float32")
    df["mc_frac"]             = (mc - mc_floor).astype("float32")
    df["mc_dev_round_1"]      = (mc - np.round(mc, 0)).astype("float32")
    df["mc_dev_round_5"]      = (mc - np.round(mc / 5) * 5).astype("float32")
    df["mc_dev_round_10"]     = (mc - np.round(mc / 10) * 10).astype("float32")
    df["mc_mod_10"]           = (mc % 10).astype("float32")
    df["mc_mod_5"]            = (mc % 5).astype("float32")
    df["mc_log1p"]            = np.log1p(mc).astype("float32")
    df["mc_sqrt"]             = np.sqrt(mc).astype("float32")
    df["tc_first_digit"]      = (tc_floor // 1000).astype("float32")
    df["tc_second_digit"]     = ((tc_floor // 100) % 10).astype("float32")
    df["tc_last_digit"]       = (tc_floor % 10).astype("float32")
    df["tc_mod_10"]           = (tc % 10).astype("float32")
    df["tc_mod_100"]          = (tc % 100).astype("float32")
    df["tc_mod_1000"]         = (tc % 1000).astype("float32")
    df["tc_round_10"]         = (np.round(tc / 10) * 10).astype("float32")
    df["tc_round_100"]        = (np.round(tc / 100) * 100).astype("float32")
    df["tc_frac"]             = (tc - tc_floor).astype("float32")
    df["tc_dev_round_10"]     = (tc - np.round(tc / 10) * 10).astype("float32")
    df["tc_dev_round_100"]    = (tc - np.round(tc / 100) * 100).astype("float32")
    df["tc_log1p"]            = np.log1p(tc).astype("float32")
    df["tc_sqrt"]             = np.sqrt(tc).astype("float32")
    df["tc_cbrt"]             = np.cbrt(tc).astype("float32")
    return df

# ══════════════════════════════════════════════════════════════════════════
# Step 4: Build Feature Matrices
# ══════════════════════════════════════════════════════════════════════════
print("Building all_base (train + origin)...", flush=True)
all_base_raw = pd.concat([X_train, X_origin], axis=0).reset_index(drop=True)
all_base_raw["TotalCharges"] = pd.to_numeric(all_base_raw["TotalCharges"], errors="coerce").fillna(0)

all_base = add_arithmetic_features(all_base_raw)
all_base = add_freq_features(all_base, all_base_raw)
all_base = add_orig_proba_features(all_base, all_base_raw)
all_base = add_distribution_features(all_base)
all_base = add_quantile_dist_features(all_base)
all_base = add_digit_features(all_base)

all_base["CAT_tenure"]         = all_base["tenure"].astype(str)
all_base["CAT_MonthlyCharges"] = all_base["MonthlyCharges"].round(2).astype(str)
all_base["CAT_TotalCharges"]   = all_base["TotalCharges"].round(0).astype(str)
all_base["CAT_tenure_group"]   = all_base["tenure_group"].astype(str)
all_base["CAT_service_count"]  = all_base["service_count"].astype(str)

# FT feature matrix: same as MLP -- drop cat string cols, keep all numerics
all_ft = all_base.drop(columns=[c for c in DROP_FOR_FT if c in all_base.columns])
all_ft = all_ft.select_dtypes(exclude="object").copy()
print(f"all_ft base shape (before fold TE): {all_ft.shape}", flush=True)

# N-gram string columns (for per-fold TE)
all_ngram_raw = all_base[NGRAM_CATS].copy().reset_index(drop=True)
BIGRAM_COLS, TRIGRAM_COLS = [], []
for c1, c2 in combinations(NGRAM_CATS, 2):
    col = f"BG_{c1}_{c2}"
    all_ngram_raw[col] = (all_base[c1].astype(str) + "_" + all_base[c2].astype(str)).values
    BIGRAM_COLS.append(col)
for c1, c2, c3 in combinations(TOP4_NGRAM, 3):
    col = f"TG_{c1}_{c2}_{c3}"
    all_ngram_raw[col] = (
        all_base[c1].astype(str) + "_" + all_base[c2].astype(str) + "_" + all_base[c3].astype(str)
    ).values
    TRIGRAM_COLS.append(col)
NGRAM_COLS = BIGRAM_COLS + TRIGRAM_COLS
print(f"N-gram cols: {len(BIGRAM_COLS)} bi-grams + {len(TRIGRAM_COLS)} tri-grams = {len(NGRAM_COLS)} total", flush=True)

# Test features
print("Building test features...", flush=True)
Xt_raw = X_test.copy()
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

Xt_ft = Xt.drop(columns=[c for c in DROP_FOR_FT if c in Xt.columns])
Xt_ft = Xt_ft.select_dtypes(exclude="object").copy()
for col in all_ft.columns:
    if col not in Xt_ft.columns:
        Xt_ft[col] = 0
Xt_ft = Xt_ft[all_ft.columns]

Xt_ngram_raw = Xt[NGRAM_CATS].copy().reset_index(drop=True)
for c1, c2 in combinations(NGRAM_CATS, 2):
    col = f"BG_{c1}_{c2}"
    Xt_ngram_raw[col] = (Xt[c1].astype(str) + "_" + Xt[c2].astype(str)).values
for c1, c2, c3 in combinations(TOP4_NGRAM, 3):
    col = f"TG_{c1}_{c2}_{c3}"
    Xt_ngram_raw[col] = (
        Xt[c1].astype(str) + "_" + Xt[c2].astype(str) + "_" + Xt[c3].astype(str)
    ).values

print(f"all_ft={all_ft.shape}  Xt_ft={Xt_ft.shape}", flush=True)

y_all_np   = Y_all.values.astype(float)
ng_all_ser = all_ngram_raw[NGRAM_COLS]

# ══════════════════════════════════════════════════════════════════════════
# Step 5: FT-Transformer Model Definition
# ══════════════════════════════════════════════════════════════════════════

class FeatureTokenizer(nn.Module):
    """Per-feature linear projection: x_i -> d_token vector."""
    def __init__(self, n_features, d_token):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_token))
        self.bias   = nn.Parameter(torch.zeros(n_features, d_token))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x):
        # x: (B, n_features)  ->  (B, n_features, d_token)
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


class TransformerBlock(nn.Module):
    """Pre-LN transformer block: LayerNorm -> Attention -> residual -> LayerNorm -> FFN -> residual."""
    def __init__(self, d_token, n_heads, d_ffn, attn_drop, ffn_drop):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_token)
        self.norm2 = nn.LayerNorm(d_token)
        self.attn  = nn.MultiheadAttention(
            d_token, n_heads, dropout=attn_drop, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_token, d_ffn),
            nn.GELU(),
            nn.Dropout(ffn_drop),
            nn.Linear(d_ffn, d_token),
            nn.Dropout(ffn_drop),
        )

    def forward(self, x):
        normed    = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class FTTransformer(nn.Module):
    """
    FT-Transformer for tabular data.
    - FeatureTokenizer maps each feature to a d_token-dim vector
    - A learnable CLS token is prepended
    - N transformer blocks (pre-LN) perform self-attention over all feature tokens
    - CLS token output is used for classification
    """
    def __init__(self, n_features, d_token=128, n_heads=8, n_layers=3,
                 d_ffn=256, attn_drop=0.2, ffn_drop=0.1):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_features, d_token)
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_token))
        nn.init.normal_(self.cls_token, std=0.02)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_token, n_heads, d_ffn, attn_drop, ffn_drop)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_token)
        self.head = nn.Linear(d_token, 1)

    def forward(self, x):
        # x: (B, n_features)
        tokens = self.tokenizer(x)                                  # (B, n_features, d_token)
        cls    = self.cls_token.expand(x.shape[0], -1, -1)          # (B, 1, d_token)
        tokens = torch.cat([cls, tokens], dim=1)                     # (B, n_features+1, d_token)
        for block in self.blocks:
            tokens = block(tokens)
        cls_out = self.norm(tokens[:, 0, :])                         # CLS token final state
        return self.head(cls_out).squeeze(-1)


def ft_predict(model, X_t, batch_size=8192):
    """X_t: GPU tensor (N, n_features). Returns numpy probabilities."""
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_t), batch_size):
            xb = X_t[i:i+batch_size]
            with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.float16,
                                    enabled=USE_AMP):
                preds.append(torch.sigmoid(model(xb)).cpu().float().numpy())
    return np.concatenate(preds)

# ══════════════════════════════════════════════════════════════════════════
# Step 6: 5-Fold CV Training
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60, flush=True)
print(f"FT-Transformer Training  ({N_FOLDS}-fold)", flush=True)
print(f"  d_token={D_TOKEN}  n_heads={N_HEADS}  n_layers={N_LAYERS}  d_ffn={D_FFN}", flush=True)
print(f"  lr={LR}  wd={WEIGHT_DECAY}  batch={BATCH_SIZE}  AMP={USE_AMP}", flush=True)
print("=" * 60, flush=True)

_dummy = FTTransformer(
    n_features=all_ft.shape[1] + len(TE_INPUT_COLS) + len(NGRAM_COLS),
    d_token=D_TOKEN, n_heads=N_HEADS, n_layers=N_LAYERS, d_ffn=D_FFN,
)
n_params = sum(p.numel() for p in _dummy.parameters())
print(f"Approx model params: {n_params:,}  (actual may vary by fold TE cols)", flush=True)
del _dummy; gc.collect()

oof_ft   = np.zeros(len(all_ft), dtype=np.float32)
test_ft  = np.zeros(n_test,     dtype=np.float32)

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=999)
t_total = time.time()

for fold, (tr_idx, val_idx) in enumerate(skf.split(all_ft, Y_all)):
    print(f"\n-- Fold {fold+1}/{N_FOLDS}  (tr={len(tr_idx):,}  va={len(val_idx):,}) --", flush=True)
    t_fold = time.time()

    X_tr  = all_ft.iloc[tr_idx].copy()
    X_val = all_ft.iloc[val_idx].copy()
    X_te  = Xt_ft.copy()
    y_tr  = Y_all.iloc[tr_idx].values
    y_val = Y_all.iloc[val_idx].values

    # TE_mean (21 cols), cv=5 — same as v9 MLP
    te_tr_raw  = all_base.iloc[tr_idx][TE_INPUT_COLS].reset_index(drop=True)
    te_val_raw = all_base.iloc[val_idx][TE_INPUT_COLS].reset_index(drop=True)
    te_te_raw  = Xt[TE_INPUT_COLS].reset_index(drop=True)
    te_enc = TargetEncoder(cv=5, shuffle=True, smooth="auto",
                           target_type="binary", random_state=999)
    enc_tr  = te_enc.fit_transform(te_tr_raw.astype(str), y_tr)
    enc_val = te_enc.transform(te_val_raw.astype(str))
    enc_te  = te_enc.transform(te_te_raw.astype(str))
    for j, col in enumerate(TE_INPUT_COLS):
        X_tr[f"TE_mean_{col}"]  = enc_tr[:, j].astype("float32")
        X_val[f"TE_mean_{col}"] = enc_val[:, j].astype("float32")
        X_te[f"TE_mean_{col}"]  = enc_te[:, j].astype("float32")

    # TE_ng_mean (19 cols), cv=5
    ng_tr  = all_ngram_raw.iloc[tr_idx][NGRAM_COLS].reset_index(drop=True)
    ng_val = all_ngram_raw.iloc[val_idx][NGRAM_COLS].reset_index(drop=True)
    ng_te  = Xt_ngram_raw[NGRAM_COLS].copy()
    te_ng  = TargetEncoder(cv=5, shuffle=True, smooth="auto",
                           target_type="binary", random_state=999)
    enc_ng_tr  = te_ng.fit_transform(ng_tr.astype(str), y_tr)
    enc_ng_val = te_ng.transform(ng_val.astype(str))
    enc_ng_te  = te_ng.transform(ng_te.astype(str))
    for j, col in enumerate(NGRAM_COLS):
        X_tr[f"TE_ng_{col}"]  = enc_ng_tr[:, j].astype("float32")
        X_val[f"TE_ng_{col}"] = enc_ng_val[:, j].astype("float32")
        X_te[f"TE_ng_{col}"]  = enc_ng_te[:, j].astype("float32")

    # StandardScaler
    scaler  = StandardScaler()
    Xn_tr   = scaler.fit_transform(X_tr.fillna(0).values).astype(np.float32)
    Xn_val  = scaler.transform(X_val.fillna(0).values).astype(np.float32)
    Xn_te   = scaler.transform(X_te.fillna(0).values).astype(np.float32)
    n_feats = Xn_tr.shape[1]
    print(f"  Features after TE: {n_feats}", flush=True)

    # ── PyTorch training ─────────────────────────────────────────────────
    # Pre-move all data to GPU to avoid per-batch CPU→GPU transfer overhead
    torch.manual_seed(999 + fold)
    X_tr_t  = torch.tensor(Xn_tr,  dtype=torch.float32).to(DEVICE)
    X_val_t = torch.tensor(Xn_val, dtype=torch.float32).to(DEVICE)
    X_te_t  = torch.tensor(Xn_te,  dtype=torch.float32).to(DEVICE)
    y_smooth = (y_tr * (1 - SMOOTH) + SMOOTH * 0.5).astype(np.float32)
    y_tr_t  = torch.tensor(y_smooth, dtype=torch.float32).to(DEVICE)
    n_tr    = len(X_tr_t)
    print(f"  GPU memory after data load: {torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    model      = FTTransformer(n_feats, D_TOKEN, N_HEADS, N_LAYERS, D_FFN, ATTN_DROP, FFN_DROP).to(DEVICE)
    opt        = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched      = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
    amp_scaler = torch.amp.GradScaler(enabled=USE_AMP)

    best_auc, bad, best_state, best_epoch = 0.0, 0, None, 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_tr, device=DEVICE)  # shuffle on GPU
        for i in range(0, n_tr - BATCH_SIZE + 1, BATCH_SIZE):
            idx = perm[i:i+BATCH_SIZE]
            Xb, yb = X_tr_t[idx], y_tr_t[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.float16,
                                    enabled=USE_AMP):
                loss = F.binary_cross_entropy_with_logits(model(Xb), yb)
            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            amp_scaler.step(opt)
            amp_scaler.update()
        sched.step()

        val_preds = ft_predict(model, X_val_t)
        val_auc   = roc_auc_score(y_val, val_preds)
        print(f"  epoch {epoch:03d} | val_auc {val_auc:.6f}", flush=True)

        if val_auc > best_auc + 1e-5:
            best_auc, bad, best_epoch = val_auc, 0, epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"  Early stop at epoch {epoch}  (best epoch={best_epoch})", flush=True)
                break

    model.load_state_dict(best_state)
    model.to(DEVICE)

    oof_ft[val_idx] = ft_predict(model, X_val_t)
    test_ft        += ft_predict(model, X_te_t) / N_FOLDS

    fold_auc = roc_auc_score(y_val, oof_ft[val_idx])
    print(f"  OK Fold {fold+1}  best_auc={fold_auc:.5f}  ({time.time()-t_fold:.0f}s)", flush=True)

    del model, opt, sched, amp_scaler, best_state, X_tr_t, X_val_t, X_te_t, y_tr_t, Xn_tr, Xn_val, Xn_te
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

print(f"\nFT OOF AUC : {roc_auc_score(Y_all, oof_ft):.5f}", flush=True)
print(f"Total time : {time.time()-t_total:.0f}s", flush=True)

np.save("submissions/oof_ft.npy",  oof_ft)
np.save("submissions/test_ft.npy", test_ft)
print("Saved submissions/oof_ft.npy  submissions/test_ft.npy", flush=True)

# ══════════════════════════════════════════════════════════════════════════
# Step 7: Hill Climbing Ensemble  (XGB + CAT + LGB + MLP + GNN + FT)
# v9 OOF arrays (xgb/cat/lgb/mlp) cover train+origin (601K rows).
# v10 GNN OOF covers train only (594K rows).
# Slice all to [:n_train] so AUC is evaluated on the same 594K rows as GNN.
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60, flush=True)
print("Hill Climbing Ensemble  (XGB + CAT + LGB + MLP + GNN + FT)", flush=True)
print("=" * 60, flush=True)

y_train = Y_train.values.astype(np.float32)   # 594K ground truth

V10_FILES = {
    "xgb": ("submissions/oof_xgb.npy", "submissions/test_xgb.npy"),
    "cat": ("submissions/oof_cat.npy",  "submissions/test_cat.npy"),
    "lgb": ("submissions/oof_lgb.npy",  "submissions/test_lgb.npy"),
    "mlp": ("submissions/oof_mlp.npy",  "submissions/test_mlp.npy"),
    "gnn": ("submissions/oof_gnn.npy",  "submissions/test_gnn.npy"),
}

oof_preds  = {}
test_preds = {}
for name, (op, tp) in V10_FILES.items():
    if os.path.exists(op) and os.path.exists(tp):
        oof_preds[name]  = np.load(op)[:n_train]
        test_preds[name] = np.load(tp)
        print(f"  Loaded {name} : oof={oof_preds[name].shape}  test={test_preds[name].shape}", flush=True)
    else:
        print(f"  WARNING: {name} not found ({op}) -- skipping", flush=True)

oof_preds["ft"]  = oof_ft[:n_train]
test_preds["ft"] = test_ft

print("\nIndividual OOF AUCs:", flush=True)
for name, oof in oof_preds.items():
    print(f"  {name:>4s}: {roc_auc_score(y_train, oof):.5f}", flush=True)

names   = list(oof_preds.keys())
oof_mat = np.column_stack([oof_preds[n] for n in names])
print("\nPairwise OOF correlations:", flush=True)
print(pd.DataFrame(oof_mat, columns=names).corr().round(4).to_string(), flush=True)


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

# ── Save submission ───────────────────────────────────────────────────────
final_preds = rank01(blend_test)
submission  = pd.DataFrame({"id": test["id"], "Churn": final_preds})
submission.to_csv("submissions/submission_v11.csv", index=False)
print(f"submissions/submission_v11.csv saved  ({len(submission)} rows)", flush=True)
print(submission.head(), flush=True)
print("\nDone!", flush=True)
