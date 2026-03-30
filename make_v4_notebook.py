#!/usr/bin/env python3
"""Generates predicting_churn_v4.ipynb"""
import json

def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": [src]}

def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [src]}

cells = []

# ── Cell 0: Title
cells.append(md(
"""# predicting_churn_v4.ipynb
## 4th Model: MLP + Hill Climbing over XGB + CAT + LGB + MLP

Strategy:
- Load v3 saved OOF/test `.npy` predictions (XGB=0.91438, CAT=0.91558, LGB=0.91679, blend=0.91735)
- Train a **5-fold MLP** on the same rich v3 feature set (92 base numeric + 19 TE_mean + 19 n-gram TE)
- MLP is structurally different from GBDTs: continuous non-linear transformations, no tree splits
- Run **hill climbing** over all 4 models in rank space to find optimal blend
"""))

# ── Cell 1: Imports
cells.append(code(
"""import numpy as np
import pandas as pd
import os
import time
from itertools import combinations

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

print("Imports OK")
os.makedirs("submissions", exist_ok=True)
"""))

# ── Cell 2: Data loading
cells.append(code(
"""sample_submission = pd.read_csv("data/sample_submission.csv")
train  = pd.read_csv("data/train.csv")
test   = pd.read_csv("data/test.csv")
origin = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

origin["TotalCharges"] = pd.to_numeric(origin["TotalCharges"], errors="coerce")
origin["TotalCharges"] = origin["TotalCharges"].fillna(
    origin["MonthlyCharges"] * origin["tenure"]
)
origin["Churn_binary"] = origin["Churn"].map({"Yes": 1, "No": 0})

X_train    = train.copy()
X_test_raw = test.copy()
Y          = train["Churn"].map({"Yes": 1, "No": 0})
X_origin   = origin.copy()
Y_origin   = origin["Churn_binary"].copy()

for col in ["customerID", "Churn", "Churn_binary"]:
    if col in X_origin.columns: X_origin.drop(col, axis=1, inplace=True)
for col in ["id", "Churn"]:
    if col in X_train.columns:  X_train.drop(col, axis=1, inplace=True)
if "id" in X_test_raw.columns: X_test_raw.drop("id", axis=1, inplace=True)

Y_all = pd.concat([Y, Y_origin], axis=0).reset_index(drop=True)
print(f"Train: {train.shape}  Test: {test.shape}  Origin: {origin.shape}")
print(f"Y_all: {len(Y_all)} rows, churn rate={Y_all.mean():.3f}")
"""))

# ── Cell 3: Constants + reference distributions
cells.append(code(
"""BASE_CAT_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod"
]
service_cols = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
NGRAM_CATS   = ["Contract", "InternetService", "PaymentMethod",
                "OnlineSecurity", "TechSupport", "PaperlessBilling"]
TOP4_NGRAM   = NGRAM_CATS[:4]
NUM_AS_CAT_COLS = ["CAT_tenure", "CAT_MonthlyCharges", "CAT_TotalCharges"]
TE_INPUT_COLS   = BASE_CAT_COLS + NUM_AS_CAT_COLS
N_FOLDS         = 5

# Reference distributions (from origin clean dataset)
orig_churners_tc = np.sort(origin.loc[origin["Churn_binary"] == 1, "TotalCharges"].dropna().values)
orig_nonchurn_tc = np.sort(origin.loc[origin["Churn_binary"] == 0, "TotalCharges"].dropna().values)
orig_all_tc      = np.sort(origin["TotalCharges"].dropna().values)
QUANTILES        = [0.25, 0.50, 0.75]
churn_qs         = {q: float(np.quantile(orig_churners_tc, q)) for q in QUANTILES}
nonchurn_qs      = {q: float(np.quantile(orig_nonchurn_tc, q)) for q in QUANTILES}
churn_tc_mean    = float(np.mean(orig_churners_tc))
churn_tc_std     = float(np.std(orig_churners_tc))
nonchurn_tc_mean = float(np.mean(orig_nonchurn_tc))
nonchurn_tc_std  = float(np.std(orig_nonchurn_tc))
IS_group_mc_means = origin.groupby("InternetService")["MonthlyCharges"].mean().to_dict()
Contract_group_tc = origin.groupby("Contract")["TotalCharges"].apply(
    lambda x: np.sort(x.dropna().values)).to_dict()
IS_group_tc_ref   = origin.groupby("InternetService")["TotalCharges"].apply(
    lambda x: np.sort(x.dropna().values)).to_dict()

# ORIG_proba maps
orig_proba_maps = {}
for col in BASE_CAT_COLS:
    if col in origin.columns:
        orig_proba_maps[col] = origin.groupby(col)["Churn_binary"].mean().to_dict()

ORIG_NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
orig_num_bin_edges, orig_num_bin_maps = {}, {}
for col in ORIG_NUM_COLS:
    vals  = origin[col].dropna()
    edges = np.linspace(vals.min(), vals.max(), 21)
    bins  = np.digitize(vals, edges[1:-1])
    temp  = pd.DataFrame({"bin": bins, "churn": origin.loc[vals.index, "Churn_binary"]})
    orig_num_bin_edges[col] = edges
    orig_num_bin_maps[col]  = temp.groupby("bin")["churn"].mean().to_dict()

print("Constants & distributions ready")
"""))

# ── Cell 4: Feature engineering functions
cells.append(code(
"""def pctrank_vs(values, reference_sorted):
    return (np.searchsorted(reference_sorted, values, side="right") / len(reference_sorted)).astype("float32")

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
    df  = df.copy()
    tc  = df["TotalCharges"].values.astype(float)
    mc  = df["MonthlyCharges"].values.astype(float)
    df["pctrank_churner_TC"]    = pctrank_vs(tc, orig_churners_tc)
    df["pctrank_nonchurner_TC"] = pctrank_vs(tc, orig_nonchurn_tc)
    df["pctrank_orig_TC"]       = pctrank_vs(tc, orig_all_tc)
    df["pctrank_churn_gap_TC"]  = (df["pctrank_churner_TC"] - df["pctrank_nonchurner_TC"]).astype("float32")
    df["zscore_churn_TC"]       = ((tc - churn_tc_mean)    / (churn_tc_std    + 1e-9)).astype("float32")
    df["zscore_nonchurner_TC"]  = ((tc - nonchurn_tc_mean) / (nonchurn_tc_std + 1e-9)).astype("float32")
    df["zscore_churn_gap_TC"]   = (df["zscore_churn_TC"] - df["zscore_nonchurner_TC"]).astype("float32")
    is_vals = df["InternetService"].values if "InternetService" in df.columns else np.zeros(len(df))
    resid   = np.array([
        mc[i] - IS_group_mc_means.get(is_vals[i], np.mean(list(IS_group_mc_means.values())))
        for i in range(len(df))
    ], dtype="float32")
    df["resid_IS_MC"] = resid
    cond_pctrank_c  = np.zeros(len(df), dtype="float32")
    cond_pctrank_is = np.zeros(len(df), dtype="float32")
    if "Contract" in df.columns:
        for grp, arr in Contract_group_tc.items():
            mask = df["Contract"].values == grp
            if mask.any() and len(arr) > 0:
                cond_pctrank_c[mask] = pctrank_vs(tc[mask], arr)
    if "InternetService" in df.columns:
        for grp, arr in IS_group_tc_ref.items():
            mask = df["InternetService"].values == grp
            if mask.any() and len(arr) > 0:
                cond_pctrank_is[mask] = pctrank_vs(tc[mask], arr)
    df["cond_pctrank_C_TC"]  = cond_pctrank_c
    df["cond_pctrank_IS_TC"] = cond_pctrank_is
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
    df       = df.copy()
    t        = df["tenure"].values.astype(float)
    mc       = df["MonthlyCharges"].values.astype(float)
    tc       = df["TotalCharges"].values.astype(float)
    mc_floor = np.floor(mc)
    tc_floor = np.floor(tc)
    # tenure (8)
    df["tenure_first_digit"]  = (t // 10).astype("float32")
    df["tenure_last_digit"]   = (t % 10).astype("float32")
    df["tenure_mod_6"]        = (t % 6).astype("float32")
    df["tenure_mod_12"]       = (t % 12).astype("float32")
    df["tenure_round_10"]     = ((t // 10) * 10).astype("float32")
    df["tenure_dev_round_10"] = (t - (t // 10) * 10).astype("float32")
    df["tenure_sqrt"]         = np.sqrt(t).astype("float32")
    df["tenure_log1p"]        = np.log1p(t).astype("float32")
    # MonthlyCharges (13)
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
    # TotalCharges (14)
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

print("Feature engineering functions defined")
"""))

# ── Cell 5: Build all_base and test features
cells.append(code(
"""print("Building all_base features...")
all_base_raw = pd.concat([X_train, X_origin], axis=0).reset_index(drop=True)
all_base_raw["TotalCharges"] = pd.to_numeric(all_base_raw["TotalCharges"], errors="coerce").fillna(0)

all_base = add_arithmetic_features(all_base_raw)
all_base = add_freq_features(all_base, all_base)         # freq ref = train+origin combined
all_base = add_orig_proba_features(all_base, all_base_raw)
all_base = add_distribution_features(all_base)
all_base = add_quantile_dist_features(all_base)
all_base = add_digit_features(all_base)
all_base["CAT_tenure"]         = all_base["tenure"].astype(str)
all_base["CAT_MonthlyCharges"] = all_base["MonthlyCharges"].round(2).astype(str)
all_base["CAT_TotalCharges"]   = all_base["TotalCharges"].round(0).astype(str)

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
print(f"N-gram cols: {len(NGRAM_COLS)} total")

# MLP base matrix: numeric only, drop raw string cols
DROP_FOR_MLP = BASE_CAT_COLS + NUM_AS_CAT_COLS
all_mlp = all_base.drop(columns=[c for c in DROP_FOR_MLP if c in all_base.columns])
all_mlp = all_mlp.select_dtypes(exclude="object").copy()
print(f"all_mlp base (before fold TE): {all_mlp.shape}")

# ── Test features ──────────────────────────────────────────────────────────
print("Building test features...")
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

Xt_ngram_raw = Xt[NGRAM_CATS].copy().reset_index(drop=True)
for c1, c2 in combinations(NGRAM_CATS, 2):
    col = f"BG_{c1}_{c2}"
    Xt_ngram_raw[col] = (Xt[c1].astype(str) + "_" + Xt[c2].astype(str)).values
for c1, c2, c3 in combinations(TOP4_NGRAM, 3):
    col = f"TG_{c1}_{c2}_{c3}"
    Xt_ngram_raw[col] = (Xt[c1].astype(str) + "_" + Xt[c2].astype(str) + "_" + Xt[c3].astype(str)).values

Xt_mlp = Xt.drop(columns=[c for c in DROP_FOR_MLP if c in Xt.columns])
Xt_mlp = Xt_mlp.select_dtypes(exclude="object").copy()
for col in all_mlp.columns:
    if col not in Xt_mlp.columns:
        Xt_mlp[col] = 0
Xt_mlp = Xt_mlp[all_mlp.columns]
print(f"Xt_mlp base: {Xt_mlp.shape}")
"""))

# ── Cell 6: MLP CV training
cells.append(code(
"""print("\\n" + "=" * 60)
print(f"MLP Training  ({N_FOLDS}-fold  seed=777)")
print("=" * 60)
t0 = time.time()

oof_mlp   = np.zeros(len(all_mlp))
preds_mlp = np.zeros(len(Xt_mlp))
mlp_aucs  = []
skf_mlp   = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=777)

for fold, (tr_idx, val_idx) in enumerate(skf_mlp.split(all_mlp, Y_all)):
    X_tr  = all_mlp.iloc[tr_idx].copy()
    X_val = all_mlp.iloc[val_idx].copy()
    X_te  = Xt_mlp.copy()
    y_tr  = Y_all.iloc[tr_idx].values
    y_val = Y_all.iloc[val_idx].values

    # ── TE_mean: BASE_CAT_COLS + NUM_AS_CAT_COLS (19 features) ────────────
    te_tr_raw  = all_base.iloc[tr_idx][TE_INPUT_COLS].reset_index(drop=True)
    te_val_raw = all_base.iloc[val_idx][TE_INPUT_COLS].reset_index(drop=True)
    te_te_raw  = Xt[TE_INPUT_COLS].reset_index(drop=True)

    te_enc  = TargetEncoder(cv=2, shuffle=True, smooth="auto", target_type="binary", random_state=777)
    enc_tr  = te_enc.fit_transform(te_tr_raw.astype(str), y_tr)
    enc_val = te_enc.transform(te_val_raw.astype(str))
    enc_te  = te_enc.transform(te_te_raw.astype(str))
    for j, col in enumerate(TE_INPUT_COLS):
        X_tr[f"TE_mean_{col}"]  = enc_tr[:, j].astype("float32")
        X_val[f"TE_mean_{col}"] = enc_val[:, j].astype("float32")
        X_te[f"TE_mean_{col}"]  = enc_te[:, j].astype("float32")

    # ── TE_ng_mean: n-gram target encoding (19 features) ──────────────────
    ng_tr  = all_ngram_raw.iloc[tr_idx][NGRAM_COLS].reset_index(drop=True)
    ng_val = all_ngram_raw.iloc[val_idx][NGRAM_COLS].reset_index(drop=True)
    ng_te  = Xt_ngram_raw[NGRAM_COLS].copy()

    te_ng      = TargetEncoder(cv=2, shuffle=True, smooth="auto", target_type="binary", random_state=777)
    enc_ng_tr  = te_ng.fit_transform(ng_tr.astype(str), y_tr)
    enc_ng_val = te_ng.transform(ng_val.astype(str))
    enc_ng_te  = te_ng.transform(ng_te.astype(str))
    for j, col in enumerate(NGRAM_COLS):
        X_tr[f"TE_ng_{col}"]  = enc_ng_tr[:, j].astype("float32")
        X_val[f"TE_ng_{col}"] = enc_ng_val[:, j].astype("float32")
        X_te[f"TE_ng_{col}"]  = enc_ng_te[:, j].astype("float32")

    # ── StandardScaler (essential for MLP convergence) ────────────────────
    scaler = StandardScaler()
    Xn_tr  = scaler.fit_transform(X_tr.fillna(0).values)
    Xn_val = scaler.transform(X_val.fillna(0).values)
    Xn_te  = scaler.transform(X_te.fillna(0).values)

    # ── MLP: 3 hidden layers, adaptive adam, early stopping ───────────────
    mlp = MLPClassifier(
        hidden_layer_sizes=(512, 256, 128),
        activation="relu",
        solver="adam",
        alpha=1e-4,                 # L2 regularization
        batch_size=2048,
        learning_rate="adaptive",
        learning_rate_init=1e-3,
        max_iter=300,
        shuffle=True,
        random_state=777,
        tol=1e-5,
        early_stopping=True,
        validation_fraction=0.05,   # 5% of fold-train for ES signal
        n_iter_no_change=15,
        verbose=False
    )
    mlp.fit(Xn_tr, y_tr)

    oof_mlp[val_idx] = mlp.predict_proba(Xn_val)[:, 1]
    preds_mlp       += mlp.predict_proba(Xn_te)[:, 1] / N_FOLDS

    auc = roc_auc_score(y_val, oof_mlp[val_idx])
    mlp_aucs.append(auc)
    print(f"  Fold {fold+1}: MLP AUC = {auc:.5f}  (epochs={mlp.n_iter_})")

print(f"MLP OOF AUC : {roc_auc_score(Y_all, oof_mlp):.5f}")
print(f"Elapsed: {time.time()-t0:.0f}s")

np.save("submissions/oof_mlp.npy",  oof_mlp)
np.save("submissions/test_mlp.npy", preds_mlp)
print("Saved oof_mlp.npy + test_mlp.npy")
"""))

# ── Cell 7: Load v3 predictions + correlation check
cells.append(code(
"""# Load v3 predictions
oof_xgb   = np.load("submissions/oof_xgb.npy")
oof_cat   = np.load("submissions/oof_cat.npy")
oof_lgb   = np.load("submissions/oof_lgb.npy")
preds_xgb = np.load("submissions/test_xgb.npy")
preds_cat = np.load("submissions/test_cat.npy")
preds_lgb = np.load("submissions/test_lgb.npy")

print("Individual OOF AUCs:")
print(f"  XGB : {roc_auc_score(Y_all, oof_xgb):.5f}")
print(f"  CAT : {roc_auc_score(Y_all, oof_cat):.5f}")
print(f"  LGB : {roc_auc_score(Y_all, oof_lgb):.5f}")
print(f"  MLP : {roc_auc_score(Y_all, oof_mlp):.5f}")

oof_df = pd.DataFrame({"xgb": oof_xgb, "cat": oof_cat, "lgb": oof_lgb, "mlp": oof_mlp})
print("\\nPairwise OOF correlations:")
print(oof_df.corr().round(4))
print("\\n(Lower MLP correlation vs GBDTs = more ensemble benefit)")
"""))

# ── Cell 8: Hill climbing over 4 models
cells.append(code(
"""print("\\n" + "=" * 60)
print("Hill Climbing Ensemble  (XGB + CAT + LGB + MLP)")
print("=" * 60)

def rank01(x):
    r = rankdata(x, method="average")
    return (r - 1.0) / (len(r) - 1.0)

oof_preds  = {"xgb": oof_xgb,   "cat": oof_cat,   "lgb": oof_lgb,   "mlp": oof_mlp}
test_preds = {"xgb": preds_xgb, "cat": preds_cat, "lgb": preds_lgb, "mlp": preds_mlp}

oof_ranks  = {k: rank01(v) for k, v in oof_preds.items()}
test_ranks = {k: rank01(v) for k, v in test_preds.items()}

# Start from best single model
best_name  = max(oof_preds, key=lambda k: roc_auc_score(Y_all, oof_preds[k]))
blend_oof  = oof_ranks[best_name].copy()
blend_test = test_ranks[best_name].copy()
effective_weights = {best_name: 1.0}
prev_auc   = roc_auc_score(Y_all, blend_oof)
print(f"Starting from: {best_name}  AUC={prev_auc:.5f}")

WEIGHTS    = np.arange(-0.5, 0.5 + 1e-9, 0.05)
TOL        = 1e-5
MAX_ITERS  = 100

for iteration in range(MAX_ITERS):
    best_auc_iter = prev_auc
    best_step     = None
    for name, ranks in oof_ranks.items():
        for w in WEIGHTS:
            if abs(w) < 1e-9:
                continue
            candidate = blend_oof + ranks * w
            auc = roc_auc_score(Y_all, candidate)
            if auc > best_auc_iter:
                best_auc_iter = auc
                best_step     = (name, w)
    if best_step is None or (best_auc_iter - prev_auc) < TOL:
        print(f"  Converged at iteration {iteration}")
        break
    name, w = best_step
    blend_oof  = blend_oof  + oof_ranks[name]  * w
    blend_test = blend_test + test_ranks[name] * w
    effective_weights[name] = effective_weights.get(name, 0.0) + w
    prev_auc = best_auc_iter
    print(f"  Iter {iteration+1}: +{name} w={w:+.3f}  blend AUC={best_auc_iter:.5f}")

print(f"\\nFinal blend OOF AUC : {roc_auc_score(Y_all, blend_oof):.5f}")
print(f"Effective weights   : {effective_weights}")
"""))

# ── Cell 9: Save submission
cells.append(code(
"""final_preds = rank01(blend_test)
output = pd.DataFrame({"id": test["id"], "Churn": final_preds})
output.to_csv("submissions/submission_v4.csv", index=False)
print(f"submissions/submission_v4.csv saved  ({len(output)} rows)")
print(output.head(10))
print("\\nDone!")
"""))

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14.3"}
    },
    "cells": cells
}

with open("predicting_churn_v4.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("predicting_churn_v4.ipynb written successfully")
print(f"Total cells: {len(cells)}")
