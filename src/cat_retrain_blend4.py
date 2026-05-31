"""
Retrain tuned CatBoost (Optuna Trial 27, OOF 0.94900) with the EXACT same
StratifiedGroupKFold CV as the other base learners, save honest OOF + test
predictions, then search the best 4-way weighted rank-blend over
{LGBM, XGB, NN, CatBoost} and cross-check with a logistic stack.

Why this is valid: the CatBoost Kaggle kernel used SEED=42, N_FOLDS=5,
StratifiedGroupKFold(shuffle=True, random_state=42), group = "Race|Year|Driver",
and the same feature set. That is identical to how the LGBM/XGB/NN OOF vectors
were produced, so all four OOF vectors are aligned row-for-row and blendable.

AUC only cares about RANK order, so we blend on ranks (sidesteps each model's
calibration-scale mismatch) and evaluate ranked blends with roc_auc_score.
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
from catboost import CatBoostClassifier, Pool

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "playground-series-s6e5"
SUB = ROOT / "submissions"
TARGET, ID = "PitNextLap", "id"
SEED, N_FOLDS = 42, 5

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
features = [c for c in train.columns if c not in (ID, TARGET)]
CAT_COLS = ["Driver", "Compound", "Race"]
# CatBoost wants categoricals as str; pass column indices.
for c in CAT_COLS:
    train[c] = train[c].astype(str)
    test[c] = test[c].astype(str)
cat_idx = [features.index(c) for c in CAT_COLS]

X, y = train[features], train[TARGET].astype(int)
Xtest = test[features]
groups = (train["Race"].astype(str) + "|" + train["Year"].astype(str)
          + "|" + train["Driver"].astype(str))
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
FOLDS = list(sgkf.split(X, y, groups))

# ---- tuned CatBoost params (Kaggle Optuna best, Trial 27, OOF 0.94900) ----
# Reproduce the sweep's exact training config: 3000 iters @ LR 0.05 + early stop.
# depth=8            oblivious-tree depth = capacity (each level doubles tree size)
# l2_leaf_reg=8.25   L2 on leaf values = primary regularizer (sweep landed fairly high)
# random_strength=0.34  noise on split scores -> fights early overfitting
# bagging_temperature=0.17  Bayesian bootstrap intensity (low = gentle row reweighting)
# border_count=227   numeric-feature binning resolution (like max_bin)
CAT_P = dict(
    loss_function="Logloss", eval_metric="AUC",
    task_type="CPU",  # local has no usable GPU for CatBoost; CPU reproduces the OOF
    iterations=3000, learning_rate=0.05,
    depth=8, l2_leaf_reg=8.250664815973078,
    random_strength=0.33697052348430434,
    bagging_temperature=0.17127943953643787,
    border_count=227,
    random_seed=SEED, verbose=0, allow_writing_files=False,
)


def run_cat():
    oof = np.zeros(len(train)); tp = np.zeros(len(test)); iters = []
    for i, (tr, va) in enumerate(FOLDS):
        tr_pool = Pool(X.iloc[tr], y.iloc[tr], cat_features=cat_idx)
        va_pool = Pool(X.iloc[va], y.iloc[va], cat_features=cat_idx)
        m = CatBoostClassifier(**CAT_P)
        m.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=150, verbose=0)
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        tp += m.predict_proba(Xtest)[:, 1] / N_FOLDS
        iters.append(m.get_best_iteration())
        print(f"  fold {i}: best_iter={m.get_best_iteration()}  "
              f"fold_auc={roc_auc_score(y.iloc[va], oof[va]):.5f}")
    print(f"  mean best_iter = {np.mean(iters):.0f}")
    return oof, tp


print("training tuned CatBoost (5 folds)...")
oof_c, tp_c = run_cat()
auc_c = roc_auc_score(y, oof_c)
print(f"CatBoost tuned OOF AUC: {auc_c:.5f}  (Kaggle sweep reported 0.94900)")
np.save(SUB / "oof_cat_tuned.npy", oof_c)
np.save(SUB / "test_cat_tuned.npy", tp_c)

# ---------- load the other three base learners ----------
oof_l = np.load(SUB / "oof_lgbm_tuned.npy"); tp_l = np.load(SUB / "test_lgbm_tuned.npy")
oof_x = np.load(SUB / "oof_xgb_tuned.npy");  tp_x = np.load(SUB / "test_xgb_tuned.npy")
oof_n = np.load(SUB / "nn_out" / "oof_nn_mlp.npy"); tp_n = np.load(SUB / "nn_out" / "test_nn_mlp.npy")

names = ["LGBM", "XGB", "NN", "CAT"]
oofs = [oof_l, oof_x, oof_n, oof_c]
tps = [tp_l, tp_x, tp_n, tp_c]
print("\n--- single-model OOF AUCs ---")
for nm, o in zip(names, oofs):
    print(f"  {nm:5s} {roc_auc_score(y, o):.5f}")

# ---------- rank-correlation: how decorrelated is CatBoost? ----------
R = np.column_stack([rankdata(o) for o in oofs])  # rank matrix
print("\n--- Spearman (rank) correlation matrix ---")
print("        " + "  ".join(f"{n:>6s}" for n in names))
cc = np.corrcoef(R, rowvar=False)
for i, n in enumerate(names):
    print(f"  {n:5s} " + "  ".join(f"{cc[i, j]:6.3f}" for j in range(len(names))))

# ---------- 4-way weighted rank-blend, optimized on OOF ----------
# Optimize convex weights (sum to 1, >=0) to maximize OOF AUC on the rank blend.
def neg_auc(w):
    w = np.clip(w, 0, None)
    if w.sum() == 0:
        return 0.0
    w = w / w.sum()
    blend = R @ w
    return -roc_auc_score(y, blend)

best = None
# multi-start so we don't get stuck; start from prior 3-way + cat at several seeds
starts = [
    np.array([0.10, 0.75, 0.15, 0.00]),  # prior 3-way, cat off
    np.array([0.10, 0.55, 0.15, 0.20]),
    np.array([0.05, 0.50, 0.15, 0.30]),
    np.array([0.25, 0.25, 0.25, 0.25]),
    np.array([0.00, 0.50, 0.20, 0.30]),
]
for s in starts:
    res = minimize(neg_auc, s, method="Nelder-Mead",
                   options=dict(maxiter=5000, xatol=1e-4, fatol=1e-7))
    if best is None or res.fun < best.fun:
        best = res
w = np.clip(best.x, 0, None); w = w / w.sum()
auc_blend = roc_auc_score(y, R @ w)
print("\n--- optimized 4-way rank-blend ---")
print("  weights: " + ", ".join(f"{n}={wi:.3f}" for n, wi in zip(names, w)))
print(f"  OOF AUC: {auc_blend:.5f}")
print(f"  (prior 3-way best was 0.95043)")

# ---------- logistic stack cross-check (honest, out-of-fold) ----------
Z = np.column_stack(oofs)
stack_oof = np.zeros(len(train))
for tr, va in FOLDS:
    lr = LogisticRegression(C=1.0, max_iter=2000)
    lr.fit(Z[tr], y.iloc[tr])
    stack_oof[va] = lr.predict_proba(Z[va])[:, 1]
print(f"\nlogistic stack (4) OOF AUC: {roc_auc_score(y, stack_oof):.5f}")

# ---------- write the best 4-way weighted-blend test submission ----------
RT = np.column_stack([rankdata(t) for t in tps])
test_blend = RT @ w
test_blend = (test_blend - test_blend.min()) / (test_blend.max() - test_blend.min())
sub = pd.DataFrame({ID: test[ID], TARGET: test_blend})
out = SUB / f"blend4_lgbm_xgb_nn_cat_oof{auc_blend:.5f}.csv"
sub.to_csv(out, index=False)
print(f"\nwrote {out}")
print("weights for the submission:", dict(zip(names, np.round(w, 4))))
