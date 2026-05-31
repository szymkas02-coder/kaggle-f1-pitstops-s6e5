"""
4-way blend assembly from PRE-COMPUTED OOF/test vectors (no model retrain here).
CatBoost was retrained on Kaggle GPU (kernel s6e5-cat-retrain, OOF 0.94899); its
vectors are aligned row-for-row with LGBM/XGB/NN because the kernel used the
identical StratifiedGroupKFold (SEED=42, group Race|Year|Driver).

AUC is rank-only -> blend on ranks; optimize convex weights to maximize OOF AUC;
cross-check with a logistic stack; write the best weighted-blend test submission.
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "playground-series-s6e5"
SUB = ROOT / "submissions"
TARGET, ID = "PitNextLap", "id"
SEED, N_FOLDS = 42, 5

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
y = train[TARGET].astype(int).values

# folds only needed for the honest logistic-stack cross-check
features = [c for c in train.columns if c not in (ID, TARGET)]
groups = (train["Race"].astype(str) + "|" + train["Year"].astype(str)
          + "|" + train["Driver"].astype(str))
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
FOLDS = list(sgkf.split(train[features], y, groups))

# ---- load the four base learners ----
oof_l = np.load(SUB / "oof_lgbm_tuned.npy"); tp_l = np.load(SUB / "test_lgbm_tuned.npy")
oof_x = np.load(SUB / "oof_xgb_tuned.npy");  tp_x = np.load(SUB / "test_xgb_tuned.npy")
oof_n = np.load(SUB / "nn_out" / "oof_nn_mlp.npy"); tp_n = np.load(SUB / "nn_out" / "test_nn_mlp.npy")
oof_c = np.load(SUB / "oof_cat_tuned.npy"); tp_c = np.load(SUB / "test_cat_tuned.npy")

names = ["LGBM", "XGB", "NN", "CAT"]
oofs = [oof_l, oof_x, oof_n, oof_c]
tps = [tp_l, tp_x, tp_n, tp_c]

print("--- single-model OOF AUCs ---")
for nm, o in zip(names, oofs):
    print(f"  {nm:5s} {roc_auc_score(y, o):.5f}  (len {len(o)})")

R = np.column_stack([rankdata(o) for o in oofs])
print("\n--- Spearman (rank) correlation matrix ---")
print("        " + "  ".join(f"{n:>6s}" for n in names))
cc = np.corrcoef(R, rowvar=False)
for i, n in enumerate(names):
    print(f"  {n:5s} " + "  ".join(f"{cc[i, j]:6.3f}" for j in range(len(names))))

# ---- optimized 4-way weighted rank-blend (convex weights, max OOF AUC) ----
def neg_auc(w):
    w = np.clip(w, 0, None)
    if w.sum() == 0:
        return 0.0
    w = w / w.sum()
    return -roc_auc_score(y, R @ w)

starts = [
    np.array([0.10, 0.75, 0.15, 0.00]),  # prior 3-way, cat off
    np.array([0.10, 0.55, 0.15, 0.20]),
    np.array([0.05, 0.50, 0.15, 0.30]),
    np.array([0.25, 0.25, 0.25, 0.25]),
    np.array([0.00, 0.50, 0.20, 0.30]),
]
best = None
for s in starts:
    res = minimize(neg_auc, s, method="Nelder-Mead",
                   options=dict(maxiter=5000, xatol=1e-4, fatol=1e-7))
    if best is None or res.fun < best.fun:
        best = res
w = np.clip(best.x, 0, None); w = w / w.sum()
auc_blend = roc_auc_score(y, R @ w)
print("\n--- optimized 4-way rank-blend ---")
print("  weights: " + ", ".join(f"{n}={wi:.3f}" for n, wi in zip(names, w)))
print(f"  OOF AUC: {auc_blend:.5f}   (prior 3-way best 0.95043)")

# also report the prior 3-way (cat off) re-optimized, for an apples comparison
def neg_auc3(w3):
    w3 = np.clip(w3, 0, None)
    if w3.sum() == 0:
        return 0.0
    w3 = w3 / w3.sum()
    R3 = np.column_stack([rankdata(oof_l), rankdata(oof_x), rankdata(oof_n)])
    return -roc_auc_score(y, R3 @ w3)
best3 = None
for s in [np.array([0.10, 0.75, 0.15]), np.array([0.2, 0.5, 0.3]), np.array([0.33, 0.34, 0.33])]:
    r = minimize(neg_auc3, s, method="Nelder-Mead", options=dict(maxiter=5000, xatol=1e-4, fatol=1e-7))
    if best3 is None or r.fun < best3.fun:
        best3 = r
print(f"  (re-opt 3-way LGBM/XGB/NN OOF: {-best3.fun:.5f})")

# ---- logistic-stack cross-check (honest, out-of-fold) ----
Z = np.column_stack(oofs)
stack_oof = np.zeros(len(train))
for tr, va in FOLDS:
    lr = LogisticRegression(C=1.0, max_iter=2000)
    lr.fit(Z[tr], y[tr])
    stack_oof[va] = lr.predict_proba(Z[va])[:, 1]
print(f"\nlogistic stack (4) OOF AUC: {roc_auc_score(y, stack_oof):.5f}")

# ---- write best 4-way weighted-blend test submission ----
RT = np.column_stack([rankdata(t) for t in tps])
test_blend = RT @ w
test_blend = (test_blend - test_blend.min()) / (test_blend.max() - test_blend.min())
sub = pd.DataFrame({ID: test[ID], TARGET: test_blend})
out = SUB / f"blend4_lgbm_xgb_nn_cat_oof{auc_blend:.5f}.csv"
sub.to_csv(out, index=False)
print(f"\nwrote {out}")
print("submission weights:", dict(zip(names, np.round(w, 4))))
print(f"IMPROVED_OVER_3WAY={auc_blend > 0.95043}")
