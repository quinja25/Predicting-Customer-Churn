#!/usr/bin/env python3
"""
train_v10.py -- GNN (GraphSAGE) as 5th ensemble model

Architecture : SAGEWithCats -- 2-layer GraphSAGE with categorical embeddings + residuals
Graph        : KNN (K=8) over OHE(16 cats) + 3.0xStandardScaler(3 nums), all train+test nodes
Node features: 25 -- 3 scaled numerics, 3 is_rare flags, 16 base-cat embeddings, 3 snapped-num embeddings
Training     : 5-fold StratifiedKFold, mini-batch subgraph sampling, AMP fp16, early stopping

Reference    : gnn-starter-cv-0-9155-with-hill-climbing-demo.ipynb  (standalone OOF ~ 0.9155)

This script trains the GNN standalone, then loads existing v9 OOF arrays
(xgb/cat/lgb/mlp) and runs 5-model hill climbing.

Outputs:
  submissions/oof_gnn.npy        GNN OOF (n_train,)
  submissions/test_gnn.npy       GNN test (n_test,)
  submissions/submission_v10.csv 5-model hill-climbing blend
  data/knn_neighbors_k8.npy      cached KNN graph  (reuse across runs)
"""

import gc
import os
import random
import sys
import time

sys.stdout.reconfigure(line_buffering=True)   # flush every line even when writing to a file

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

try:
    from torch_geometric.data import Data
    from torch_geometric.nn import SAGEConv
except ImportError:
    raise ImportError(
        "torch-geometric is required.\n"
        "  pip install torch-geometric\n"
        "  pip install torch-scatter torch-sparse "
        "-f https://data.pyg.org/whl/torch-2.4.0+cu124.html"
    )

print("=" * 60, flush=True)
print("train_v10.py  --  GNN (GraphSAGE) + 5-model hill climbing", flush=True)
print("=" * 60, flush=True)

os.makedirs("submissions", exist_ok=True)
os.makedirs("data", exist_ok=True)

# ── Reproducibility ───────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {DEVICE}", flush=True)
if DEVICE.type == "cuda":
    print(f"GPU    : {torch.cuda.get_device_name(0)}", flush=True)

# ── Column definitions ────────────────────────────────────────────────────
BASE_CATS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
BASE_NUMS = ["tenure", "MonthlyCharges", "TotalCharges"]

# ── GNN hyperparameters ───────────────────────────────────────────────────
K                = 8        # KNN neighbours per node
GRAPH_NUM_MULT   = 3.0      # upweight numerics in KNN feature space
RARE_MIN_COUNT   = 25       # value is "frequent" if count >= this in train
FANOUTS          = [6, 4]   # 2-hop subgraph sampling: 6 at hop1, 4 at hop2
HIDDEN           = 128
DROPOUT          = 0.20
LR               = 1e-3
WEIGHT_DECAY     = 3e-4
EPS_SMOOTH       = 0.01     # SmoothBCE: label eps toward 0.5
N_FOLDS          = 5
EPOCHS           = 50       # reference used 5 on 10K nodes; 848K needs more steps
MIN_EPOCHS       = 6        # don't early-stop before this epoch
PATIENCE         = 8        # stop if val AUC doesn't improve for this many epochs
VAL_EVERY        = 1        # validate every epoch
BATCH_SIZE       = 8192
INFER_BATCH_SIZE = 16384
USE_AMP          = (DEVICE.type == "cuda")
NEIGHBORS_PATH   = "data/knn_neighbors_k8.npy"

# ══════════════════════════════════════════════════════════════════════════
# Step 1: Data Loading
# ══════════════════════════════════════════════════════════════════════════
print("\nLoading data...", flush=True)
train = pd.read_csv("data/train.csv")
test  = pd.read_csv("data/test.csv")

for df in [train, test]:
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

y_train = train["Churn"].map({"Yes": 1, "No": 0}).values.astype(np.float32)
n_train = len(train)
n_test  = len(test)

X_train_raw = train.drop(columns=["id", "Churn"], errors="ignore")
X_test_raw  = test.drop(columns=["id"], errors="ignore")

# All nodes: train rows first (0..n_train-1), test rows after (n_train..N-1)
all_df = pd.concat([X_train_raw, X_test_raw], ignore_index=True)
N = len(all_df)
print(f"Train: {n_train}  Test: {n_test}  Total nodes: {N}", flush=True)

# Labels for all nodes -- test nodes get dummy 0, never used in loss
y_full = np.concatenate([y_train, np.zeros(n_test, dtype=np.float32)])

# ══════════════════════════════════════════════════════════════════════════
# Step 2: Numeric Snapping
# Rare values (count < RARE_MIN_COUNT in train) are snapped to the nearest
# frequent value.  This prevents rare floats from fragmenting the embedding
# space when the snapped column is used as a categorical feature.
# ══════════════════════════════════════════════════════════════════════════
def build_numeric_snapper(train_series):
    """
    Fit a snapper on train_series.
    Returns a transform(series) -> (snapped_float32, is_rare_float32).
    """
    s = pd.to_numeric(train_series, errors="coerce").astype(np.float32)
    vc = s.value_counts(dropna=False)
    freq_vals = np.sort(np.array(
        [v for v in vc[vc >= RARE_MIN_COUNT].index.values if pd.notna(v)],
        dtype=np.float32,
    ))
    if freq_vals.size == 0:
        freq_vals = np.sort(s.dropna().unique().astype(np.float32))

    def transform(series):
        x = pd.to_numeric(series, errors="coerce").astype(np.float32).values
        is_nan = np.isnan(x)

        # Vectorized membership check via searchsorted
        is_rare = np.ones(len(x), dtype=np.float32)
        if freq_vals.size > 0:
            valid = ~is_nan
            xv = x[valid]
            pos = np.searchsorted(freq_vals, xv, side="left")
            in_b = pos < len(freq_vals)
            match = np.zeros(len(xv), dtype=bool)
            match[in_b] = freq_vals[pos[in_b]] == xv[in_b]
            is_rare[valid] = (~match).astype(np.float32)

        # Snap rare (non-nan) values to nearest frequent value
        x_snapped = x.copy()
        snap_idx = np.where((~is_nan) & (is_rare == 1.0))[0]
        if snap_idx.size > 0 and freq_vals.size > 0:
            v   = x[snap_idx]
            pos = np.clip(np.searchsorted(freq_vals, v), 0, len(freq_vals) - 1)
            lft = np.clip(pos - 1, 0, len(freq_vals) - 1)
            use_right = np.abs(v - freq_vals[pos]) <= np.abs(v - freq_vals[lft])
            x_snapped[snap_idx] = np.where(use_right, freq_vals[pos], freq_vals[lft])
        return x_snapped.astype(np.float32), is_rare

    return transform


print("Building numeric snappers (fit on train only)...", flush=True)
snappers = {col: build_numeric_snapper(all_df.iloc[:n_train][col]) for col in BASE_NUMS}

for col in BASE_NUMS:
    snapped, is_rare = snappers[col](all_df[col])
    all_df[f"{col}__cat"]    = snapped.astype(str)   # will be label-encoded -> embedding
    all_df[f"{col}__is_rare"] = is_rare               # binary flag -> appended to x_num

# ══════════════════════════════════════════════════════════════════════════
# Step 3: Node Feature Matrices
#   x_num: (N, 6)  -- 3 StandardScaled numerics + 3 is_rare binary flags
#   x_cat: (N, 19) -- int32 codes for 16 BASE_CATS + 3 snapped numerics
# ══════════════════════════════════════════════════════════════════════════
print("Building node feature matrices...", flush=True)

# Numeric (fit scaler on train only)
num_scaler = StandardScaler()
num_scaler.fit(all_df.iloc[:n_train][BASE_NUMS].astype(np.float32))
Xn_all = num_scaler.transform(all_df[BASE_NUMS].astype(np.float32))          # (N, 3)

Xr_all = np.column_stack(
    [all_df[f"{col}__is_rare"].values for col in BASE_NUMS]
).astype(np.float32)                                                           # (N, 3)

Xn_all_full = np.concatenate([Xn_all, Xr_all], axis=1).astype(np.float32)    # (N, 6)

# Categorical (LabelEncode over full all_df so train+test share same vocab)
CAT_EMB_COLS = BASE_CATS + [f"{col}__cat" for col in BASE_NUMS]               # 19 cols
le_maps = {}
Xc_all = np.zeros((N, len(CAT_EMB_COLS)), dtype=np.int32)
for i, col in enumerate(CAT_EMB_COLS):
    vals = all_df[col].astype(str).fillna("__nan__").values
    le   = LabelEncoder()
    Xc_all[:, i] = le.fit_transform(vals).astype(np.int32)
    le_maps[col] = le

cat_cardinals = [len(le_maps[c].classes_) for c in CAT_EMB_COLS]
print(f"  x_num shape: ({N}, 6)  x_cat shape: ({N}, {len(CAT_EMB_COLS)})", flush=True)
print(f"  cat cardinals: {cat_cardinals}", flush=True)

# ══════════════════════════════════════════════════════════════════════════
# Step 4: KNN Graph Construction (cached to disk)
# KNN features: OHE(16 BASE_CATS)  +  StandardScaler(3 nums) * GRAPH_NUM_MULT
# ══════════════════════════════════════════════════════════════════════════
if os.path.exists(NEIGHBORS_PATH):
    print(f"\nLoading cached KNN graph from {NEIGHBORS_PATH}...", flush=True)
    neighbors = np.load(NEIGHBORS_PATH)
    print(f"  Loaded: {neighbors.shape}  dtype={neighbors.dtype}", flush=True)
else:
    print(f"\nBuilding KNN graph (K={K}) on {N} nodes...", flush=True)
    t_knn = time.time()

    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    X_graph_cat = ohe.fit_transform(all_df[BASE_CATS].astype(str))            # (N, ~30)

    gns = StandardScaler()
    X_graph_num = gns.fit_transform(
        all_df[BASE_NUMS].astype(np.float32)
    ) * GRAPH_NUM_MULT                                                         # (N, 3)

    X_graph = np.concatenate([X_graph_cat, X_graph_num], axis=1).astype(np.float32)
    print(f"  KNN feature matrix: {X_graph.shape}", flush=True)

    # Priority: cuML (GPU, exact) -> faiss (CPU, exact) -> sklearn (CPU, slow fallback)
    try:
        from cuml.neighbors import NearestNeighbors as cuNNN
        import cupy as cp
        print("  Using cuML (GPU) for KNN...", flush=True)
        knn = cuNNN(n_neighbors=K)
        knn.fit(cp.array(X_graph))
        _, idx = knn.kneighbors(cp.array(X_graph))
        neighbors = cp.asnumpy(idx).astype(np.int32)
    except ImportError:
        try:
            import faiss
            d = X_graph.shape[1]
            print(f"  Using faiss-cpu (IndexFlatL2, d={d}) for KNN...", flush=True)
            index = faiss.IndexFlatL2(d)
            index.add(X_graph)
            _, idx = index.search(X_graph, K)
            neighbors = idx.astype(np.int32)
        except ImportError:
            print("  faiss not found, using sklearn (may take ~30 min)...", flush=True)
            knn = NearestNeighbors(n_neighbors=K, algorithm="auto", n_jobs=-1)
            knn.fit(X_graph)
            _, idx = knn.kneighbors(X_graph)
            neighbors = idx.astype(np.int32)

    print(f"  KNN done in {time.time() - t_knn:.1f}s  shape={neighbors.shape}", flush=True)
    np.save(NEIGHBORS_PATH, neighbors)
    print(f"  Saved to {NEIGHBORS_PATH}", flush=True)
    del X_graph, X_graph_cat, X_graph_num
    gc.collect()

# ══════════════════════════════════════════════════════════════════════════
# Step 5: Model Definition
# ══════════════════════════════════════════════════════════════════════════
def emb_dim_from_card(card: int) -> int:
    """Embedding dim = round(1.8 * card^0.25), clipped to [4, 24]."""
    d = int(round(1.8 * (max(2, int(card)) ** 0.25)))
    return int(np.clip(d, 4, 24))


class CatEmbed(nn.Module):
    """Per-column learned embeddings, concatenated."""
    def __init__(self, cardinals):
        super().__init__()
        self.embs = nn.ModuleList(
            [nn.Embedding(max(2, int(c)), emb_dim_from_card(c)) for c in cardinals]
        )
        self.out_dim = sum(emb_dim_from_card(max(2, int(c))) for c in cardinals)
        for e in self.embs:
            nn.init.normal_(e.weight, mean=0.0, std=0.02)

    def forward(self, x_cat):
        return torch.cat([e(x_cat[:, j]) for j, e in enumerate(self.embs)], dim=1)


class SAGEWithCats(nn.Module):
    """
    2-layer GraphSAGE with:
      - Categorical embeddings for 19 categorical features
      - 6 numeric input features (3 scaled + 3 is_rare)
      - LayerNorm + 0.5-weight residuals after each SAGEConv
      - 2-layer MLP head (128 -> 64 -> 1)
    """
    def __init__(self, num_in, cat_cardinals, hidden=128, dropout=0.20):
        super().__init__()
        self.cat_embed = CatEmbed(cat_cardinals)
        in_dim = num_in + self.cat_embed.out_dim

        self.lin_in = nn.Linear(in_dim, hidden)
        self.conv1  = SAGEConv(hidden, hidden)
        self.conv2  = SAGEConv(hidden, hidden)
        self.norm1  = nn.LayerNorm(hidden)
        self.norm2  = nn.LayerNorm(hidden)
        self.drop   = dropout

        self.head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, data):
        zc = self.cat_embed(data.x_cat)
        x  = torch.cat([data.x_num, zc], dim=1)
        x  = F.dropout(F.relu(self.lin_in(x)), p=self.drop, training=self.training)

        x1 = F.relu(self.norm1(self.conv1(x, data.edge_index)))
        x1 = F.dropout(x1, p=self.drop, training=self.training)
        x  = x + 0.5 * x1                              # residual

        x2 = F.relu(self.norm2(self.conv2(x, data.edge_index)))
        x2 = F.dropout(x2, p=self.drop, training=self.training)
        x  = x + 0.5 * x2                              # residual

        return self.head(x).squeeze(-1)


class SmoothBCE(nn.Module):
    """BCE with label smoothing: target 0 -> eps/2, target 1 -> 1-eps/2."""
    def __init__(self, eps=0.01):
        super().__init__()
        self.eps = eps

    def forward(self, logits, targets):
        t = targets * (1 - self.eps) + 0.5 * self.eps
        return F.binary_cross_entropy_with_logits(logits, t)


# ══════════════════════════════════════════════════════════════════════════
# Step 6: Subgraph Builder
# Uses a global position array for O(1) reverse-index lookups (avoids
# building a Python dict per batch).
# ══════════════════════════════════════════════════════════════════════════
global_pos = np.full(N, -1, dtype=np.int32)   # global_pos[node] = local_idx or -1

# Pin CPU tensors once; individual batches are sliced and moved to GPU
x_num_cpu = torch.tensor(Xn_all_full, dtype=torch.float32)
x_cat_cpu = torch.tensor(Xc_all,      dtype=torch.long)
y_cpu     = torch.tensor(y_full,       dtype=torch.float32)


def build_subgraph(seed_nodes, fanouts, device, offset=0):
    """
    Build a mini-batch subgraph Data object.

    seed_nodes : 1-D int array -- train or test node indices
    fanouts    : [f1, f2] -- how many neighbours to sample at each hop
    offset     : rotation into the K neighbour columns (epoch % K) for implicit
                 augmentation without storing extra data
    """
    seed_nodes = np.asarray(seed_nodes, dtype=np.int32)
    frontier   = seed_nodes
    collected  = [seed_nodes]

    for hop, fanout in enumerate(fanouts):
        nbr   = neighbors[frontier]                     # (frontier_size, K)
        start = (offset + hop) % K
        cols  = (np.arange(fanout) + start) % K
        frontier = np.unique(nbr[:, cols].reshape(-1))
        collected.append(frontier)

    all_nodes = np.unique(np.concatenate(collected))    # all unique nodes in subgraph
    m         = len(all_nodes)

    # Assign temporary local indices
    global_pos[all_nodes] = np.arange(m, dtype=np.int32)
    seed_local = global_pos[seed_nodes].astype(np.int64)

    # Build directed edge_index: all KNN edges whose both endpoints are in all_nodes
    sub_nbr   = neighbors[all_nodes]                    # (m, K)
    dst_local = global_pos[sub_nbr.reshape(-1)].reshape(m, K)
    valid     = dst_local >= 0
    src_idx   = np.repeat(np.arange(m, dtype=np.int64), K)[valid.reshape(-1)]
    dst_idx   = dst_local[valid].astype(np.int64)
    edge_index = torch.tensor(
        np.vstack([src_idx, dst_idx]), dtype=torch.long, device=device
    )

    batch = Data(
        x_num      = x_num_cpu[all_nodes].to(device, non_blocking=True),
        x_cat      = x_cat_cpu[all_nodes].to(device, non_blocking=True),
        y          = y_cpu[all_nodes].to(device, non_blocking=True),
        edge_index = edge_index,
    )
    batch.seed_local = torch.tensor(seed_local, device=device)

    global_pos[all_nodes] = -1   # reset for next call
    return batch


def predict_nodes(model, node_indices, device):
    """Batch inference over node_indices; returns sigmoid probabilities."""
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(node_indices), INFER_BATCH_SIZE):
            seeds = node_indices[i : i + INFER_BATCH_SIZE]
            batch = build_subgraph(seeds, FANOUTS, device, offset=0)
            out   = torch.sigmoid(model(batch)[batch.seed_local]).cpu().numpy()
            preds.append(out)
            del batch, out
    return np.concatenate(preds)


# ══════════════════════════════════════════════════════════════════════════
# Step 7: 5-Fold CV Training
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60, flush=True)
print(f"GNN Training  ({N_FOLDS}-fold  SAGEWithCats  EPOCHS<={EPOCHS})", flush=True)
print(f"  hidden={HIDDEN}  dropout={DROPOUT}  lr={LR}  wd={WEIGHT_DECAY}", flush=True)
print(f"  fanouts={FANOUTS}  batch={BATCH_SIZE}  AMP={USE_AMP}", flush=True)
print("=" * 60, flush=True)

# Show model size
_dummy = SAGEWithCats(num_in=6, cat_cardinals=cat_cardinals, hidden=HIDDEN).to("cpu")
n_params = sum(p.numel() for p in _dummy.parameters())
print(f"Model params: {n_params:,}", flush=True)
del _dummy

oof_gnn  = np.zeros(n_train, dtype=np.float32)
test_gnn = np.zeros(n_test,  dtype=np.float32)
test_idx = np.arange(n_train, N, dtype=np.int32)   # test node indices in all_df

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
t_total = time.time()

for fold, (tr_idx, va_idx) in enumerate(skf.split(np.arange(n_train), y_train)):
    print(f"\n-- Fold {fold + 1}/{N_FOLDS}  (tr={len(tr_idx):,}  va={len(va_idx):,}) --", flush=True)
    t_fold = time.time()

    torch.manual_seed(SEED + fold)
    model   = SAGEWithCats(num_in=6, cat_cardinals=cat_cardinals,
                           hidden=HIDDEN, dropout=DROPOUT).to(DEVICE)
    opt     = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = SmoothBCE(eps=EPS_SMOOTH)
    scaler  = torch.amp.GradScaler(enabled=USE_AMP)

    best_auc   = 0.0
    best_state = None
    bad        = 0
    tr_perm    = tr_idx.copy()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        np.random.shuffle(tr_perm)
        offset       = epoch % K
        epoch_losses = []

        for i in range(0, len(tr_perm), BATCH_SIZE):
            seeds = tr_perm[i : i + BATCH_SIZE]
            batch = build_subgraph(seeds, FANOUTS, DEVICE, offset=offset)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16,
                                enabled=USE_AMP):
                logits = model(batch)
                loss   = loss_fn(logits[batch.seed_local], batch.y[batch.seed_local])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            epoch_losses.append(loss.item())
            del batch, logits, loss

        # Validation
        if epoch % VAL_EVERY == 0 or epoch == 1:
            val_preds = predict_nodes(model, va_idx, DEVICE)
            val_auc   = roc_auc_score(y_train[va_idx], val_preds)
            print(
                f"  epoch {epoch:02d} | "
                f"loss {np.mean(epoch_losses):.5f} | "
                f"val_auc {val_auc:.6f}",
                flush=True,
            )

            if val_auc > best_auc + 1e-6:
                best_auc   = val_auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                bad        = 0
            else:
                bad += 1
                if epoch >= MIN_EPOCHS and bad >= PATIENCE:
                    print(f"  Early stop (patience={PATIENCE})", flush=True)
                    break

    # Reload best checkpoint
    model.load_state_dict(best_state)
    model.to(DEVICE)

    oof_gnn[va_idx] = predict_nodes(model, va_idx, DEVICE)
    test_gnn       += predict_nodes(model, test_idx, DEVICE) / N_FOLDS

    fold_auc = roc_auc_score(y_train[va_idx], oof_gnn[va_idx])
    print(f"  OK Fold {fold + 1}  best_auc={fold_auc:.5f}  ({time.time()-t_fold:.0f}s)", flush=True)

    del model, opt, scaler, best_state
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

print(f"\nGNN OOF AUC : {roc_auc_score(y_train, oof_gnn):.5f}", flush=True)
print(f"Total time  : {time.time()-t_total:.0f}s", flush=True)

np.save("submissions/oof_gnn.npy",  oof_gnn)
np.save("submissions/test_gnn.npy", test_gnn)
print("Saved submissions/oof_gnn.npy  submissions/test_gnn.npy", flush=True)

# ══════════════════════════════════════════════════════════════════════════
# Step 8: Hill Climbing Ensemble  (XGB + CAT + LGB + MLP + GNN)
# Uses convex formulation: blend = blend*(1-w) + new_model*w
# v9 OOF arrays cover train+origin (601K rows); slice to n_train to align
# with GNN OOF (train-only, 594K rows).
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60, flush=True)
print("Hill Climbing Ensemble  (XGB + CAT + LGB + MLP + GNN)", flush=True)
print("=" * 60, flush=True)

V9_FILES = {
    "xgb": ("submissions/oof_xgb.npy", "submissions/test_xgb.npy"),
    "cat": ("submissions/oof_cat.npy",  "submissions/test_cat.npy"),
    "lgb": ("submissions/oof_lgb.npy",  "submissions/test_lgb.npy"),
    "mlp": ("submissions/oof_mlp.npy",  "submissions/test_mlp.npy"),
}

oof_preds  = {}
test_preds = {}
for name, (op, tp) in V9_FILES.items():
    if os.path.exists(op) and os.path.exists(tp):
        oof_preds[name]  = np.load(op)[:n_train]  # slice to train-only rows
        test_preds[name] = np.load(tp)
        print(f"  Loaded {name} : oof={oof_preds[name].shape}  test={test_preds[name].shape}", flush=True)
    else:
        print(f"  WARNING: {name} files not found at {op} / {tp} -- skipping", flush=True)

oof_preds["gnn"]  = oof_gnn
test_preds["gnn"] = test_gnn

print("\nIndividual OOF AUCs:", flush=True)
for name, oof in oof_preds.items():
    print(f"  {name:>4s}: {roc_auc_score(y_train, oof):.5f}", flush=True)

names = list(oof_preds.keys())
oof_mat = np.column_stack([oof_preds[n] for n in names])
print("\nPairwise OOF correlations:", flush=True)
print(pd.DataFrame(oof_mat, columns=names).corr().round(4), flush=True)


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

# Convex hill climbing (reference formulation: blend = blend*(1-w) + model*w)
WEIGHTS   = np.arange(-0.5, 0.5 + 1e-9, 0.01)   # 101 candidate weights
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

# ══════════════════════════════════════════════════════════════════════════
# Step 9: Save Submission
# ══════════════════════════════════════════════════════════════════════════
final_preds = rank01(blend_test)
submission  = pd.DataFrame({"id": test["id"], "Churn": final_preds})
submission.to_csv("submissions/submission_v10.csv", index=False)
print(f"submissions/submission_v10.csv saved  ({len(submission)} rows)", flush=True)
print(submission.head(), flush=True)
print("\nDone!", flush=True)
