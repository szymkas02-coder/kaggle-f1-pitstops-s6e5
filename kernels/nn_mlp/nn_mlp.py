"""
S6E5 — Entity-embedding MLP (Kaggle GPU kernel; local CPU dry-run via N_EPOCHS=1).

Purpose: the DIVERSE, non-tree member. GBDTs partition feature space into
axis-aligned boxes; an MLP learns smooth distributed representations -> errors
much less correlated with GBDTs (~0.90 vs the 0.984 we saw GBDT-to-GBDT) -> the
blend gets real lift, not the +0.00008 a 3rd GBDT would give.

Design choices (annotated):
- Entity embeddings for high-card categoricals (Driver=887, Race=26, Compound=5,
  Year=4). Each level -> a learned dense vector; the net discovers a smooth
  "driver space". This is how NNs match GBDTs on categorical-dominated tabular data.
- Numeric features: clip to robust quantiles then standardize. Raw cols have huge
  outliers (LapTime_Delta +/-2400) that would dominate gradients otherwise.
- MLP: BatchNorm + ReLU + Dropout. BN stabilizes training on mixed-scale inputs;
  dropout regularizes the wide first layers.
- SAME StratifiedGroupKFold(Race|Year|Driver) CV as every other model -> OOF blends
  honestly. BCE loss, AdamW, early stopping on fold AUC, snapshot best epoch.
"""
import os, json, warnings, time
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn

SEED, N_FOLDS = 42, 5
N_EPOCHS = int(os.environ.get("N_EPOCHS", "60"))
BATCH = int(os.environ.get("BATCH", "4096"))
PATIENCE = int(os.environ.get("PATIENCE", "8"))
torch.manual_seed(SEED); np.random.seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _find_data() -> Path:
    cands = [Path("/kaggle/input/playground-series-s6e5")]
    kin = Path("/kaggle/input")
    if kin.exists():
        cands += [p.parent for p in kin.glob("**/train.csv")]
    cands.append(Path(__file__).resolve().parents[2] / "data" / "playground-series-s6e5")
    for c in cands:
        if (c / "train.csv").exists():
            return c
    raise FileNotFoundError("train.csv not found")

DATA = _find_data()
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
print("DATA:", DATA, "| device:", DEV)

TARGET, ID = "PitNextLap", "id"
CAT_COLS = ["Driver", "Race", "Compound", "Year"]   # Year embedded (4 levels + artifact)
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
NUM_COLS = [c for c in train.columns if c not in [ID, TARGET] + CAT_COLS]

# ---- encode categoricals to contiguous int codes (shared train+test vocab) ----
cat_sizes = {}
for c in CAT_COLS:
    vals = pd.concat([train[c], test[c]]).astype(str)
    cats = pd.Categorical(vals).categories
    cat_sizes[c] = len(cats) + 1  # +1 for unseen/pad index 0
    train[c] = pd.Categorical(train[c].astype(str), categories=cats).codes + 1
    test[c] = pd.Categorical(test[c].astype(str), categories=cats).codes + 1

# ---- numeric: clip to [1%,99%] quantiles then standardize (robust to outliers) ----
num_stats = {}
for c in NUM_COLS:
    lo, hi = train[c].quantile(0.01), train[c].quantile(0.99)
    train[c] = train[c].clip(lo, hi); test[c] = test[c].clip(lo, hi)
    mu, sd = train[c].mean(), train[c].std() + 1e-6
    train[c] = (train[c] - mu) / sd; test[c] = (test[c] - mu) / sd
    num_stats[c] = (float(lo), float(hi), float(mu), float(sd))

y = train[TARGET].astype(np.float32).values
Xc = train[CAT_COLS].values.astype(np.int64)
Xn = train[NUM_COLS].values.astype(np.float32)
Xc_t = test[CAT_COLS].values.astype(np.int64)
Xn_t = test[NUM_COLS].values.astype(np.float32)
groups = (train["Race"].astype(str) + "|" + train["Year"].astype(str)
          + "|" + train["Driver"].astype(str))


def emb_dim(n):  # heuristic: ~half the cardinality, capped at 50
    return int(min(50, (n + 1) // 2))


class EmbMLP(nn.Module):
    def __init__(self, cat_sizes, n_num, hidden=(256, 128, 64), p=0.3):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(cat_sizes[c], emb_dim(cat_sizes[c]))
                                   for c in CAT_COLS])
        emb_total = sum(emb_dim(cat_sizes[c]) for c in CAT_COLS)
        self.emb_drop = nn.Dropout(0.1)
        layers, d = [], emb_total + n_num
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p)]
            d = h
        layers += [nn.Linear(d, 1)]
        self.mlp = nn.Sequential(*layers)

    def forward(self, xc, xn):
        e = torch.cat([emb(xc[:, i]) for i, emb in enumerate(self.embs)], dim=1)
        e = self.emb_drop(e)
        return self.mlp(torch.cat([e, xn], dim=1)).squeeze(1)


def make_loader(xc, xn, yy=None, shuffle=False):
    t = [torch.tensor(xc), torch.tensor(xn)]
    if yy is not None:
        t.append(torch.tensor(yy))
    ds = torch.utils.data.TensorDataset(*t)
    return torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=shuffle,
                                       num_workers=0, drop_last=False)


sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
oof = np.zeros(len(train)); test_pred = np.zeros(len(test))

for fold, (tr, va) in enumerate(sgkf.split(Xn, y, groups)):
    model = EmbMLP(cat_sizes, len(NUM_COLS)).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS)
    lossf = nn.BCEWithLogitsLoss()
    tl = make_loader(Xc[tr], Xn[tr], y[tr], shuffle=True)
    vl = make_loader(Xc[va], Xn[va])
    best_auc, best_state, bad = -1, None, 0
    for ep in range(N_EPOCHS):
        model.train()
        for xc, xn, yy in tl:
            xc, xn, yy = xc.to(DEV), xn.to(DEV), yy.to(DEV)
            opt.zero_grad()
            loss = lossf(model(xc, xn), yy)
            loss.backward(); opt.step()
        sched.step()
        model.eval(); preds = []
        with torch.no_grad():
            for xc, xn in vl:
                preds.append(torch.sigmoid(model(xc.to(DEV), xn.to(DEV))).cpu().numpy())
        va_pred = np.concatenate(preds)
        auc = roc_auc_score(y[va], va_pred)
        if auc > best_auc:
            best_auc, bad = auc, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_va = va_pred
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    oof[va] = best_va
    model.eval(); tp = []
    with torch.no_grad():
        for xc, xn in make_loader(Xc_t, Xn_t):
            tp.append(torch.sigmoid(model(xc.to(DEV), xn.to(DEV))).cpu().numpy())
    test_pred += np.concatenate(tp) / N_FOLDS
    print(f"fold {fold}: best AUC={best_auc:.5f}")

oof_auc = roc_auc_score(y, oof)
print(f"\nOOF AUC: {oof_auc:.5f}")
np.save(WORK / "oof_nn_mlp.npy", oof)
np.save(WORK / "test_nn_mlp.npy", test_pred)
sub = pd.DataFrame({ID: test[ID], TARGET: test_pred})
sub.to_csv(WORK / f"nn_mlp_oof{oof_auc:.5f}.csv", index=False)
print("wrote submission + oof")
