"""
S6E5 — CatBoost FINAL retrain (Kaggle GPU kernel).

Retrains the Optuna-tuned CatBoost (Trial 27, OOF 0.94900) across the EXACT same
StratifiedGroupKFold CV used by every other base learner, and saves honest,
row-aligned OOF + test prediction vectors so the blend can be assembled locally.

Why a kernel: CatBoost ordered boosting is compute-heavy; on GPU this is minutes,
on local CPU it was hours. We only need the two .npy vectors back.

CV MUST match the other members exactly:
  SEED=42, N_FOLDS=5, StratifiedGroupKFold(shuffle=True, random_state=42),
  group = "Race|Year|Driver", features = all cols except id/target.
"""
import os, json
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier, Pool

SEED, N_FOLDS = 42, 5
DEVICE = os.environ.get("CAT_TASK_TYPE", "GPU")
TARGET, ID = "PitNextLap", "id"
CAT_COLS = ["Driver", "Compound", "Race"]


def _find_data() -> Path:
    kin = Path("/kaggle/input")
    cands = [Path("/kaggle/input/playground-series-s6e5")]
    if kin.exists():
        cands += [p.parent for p in kin.glob("**/train.csv")]
    cands.append(Path(__file__).resolve().parents[2] / "data" / "playground-series-s6e5")
    for c in cands:
        if (c / "train.csv").exists():
            return c
    listing = [str(p) for p in kin.glob("*")] if kin.exists() else "(missing)"
    raise FileNotFoundError(f"train.csv not found. /kaggle/input: {listing}")


DATA = _find_data()
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
print("DATA:", DATA, "| task_type:", DEVICE)

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
features = [c for c in train.columns if c not in (ID, TARGET)]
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

# tuned CatBoost params (Optuna best, Trial 27 -> OOF 0.94900), exact sweep config
CAT_P = dict(
    loss_function="Logloss", eval_metric="AUC",
    task_type=DEVICE, devices="0",
    iterations=3000, learning_rate=0.05,
    depth=8, l2_leaf_reg=8.250664815973078,
    random_strength=0.33697052348430434,
    bagging_temperature=0.17127943953643787,
    border_count=227,
    random_seed=SEED, verbose=0, allow_writing_files=False,
)

oof = np.zeros(len(train)); tp = np.zeros(len(test)); iters = []
for i, (tr, va) in enumerate(FOLDS):
    tr_pool = Pool(X.iloc[tr], y.iloc[tr], cat_features=cat_idx)
    va_pool = Pool(X.iloc[va], y.iloc[va], cat_features=cat_idx)
    m = CatBoostClassifier(**CAT_P)
    m.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=150, verbose=0)
    oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    tp += m.predict_proba(Xtest)[:, 1] / N_FOLDS
    iters.append(m.get_best_iteration())
    print(f"fold {i}: best_iter={m.get_best_iteration()} "
          f"auc={roc_auc_score(y.iloc[va], oof[va]):.5f}", flush=True)

auc = roc_auc_score(y, oof)
print(f"\nCatBoost OOF AUC: {auc:.5f}  (sweep reported 0.94900)")
print(f"mean best_iter: {np.mean(iters):.0f}")

np.save(WORK / "oof_cat_tuned.npy", oof)
np.save(WORK / "test_cat_tuned.npy", tp)
(WORK / "cat_retrain_meta.json").write_text(json.dumps(
    {"oof_auc": float(auc), "mean_best_iter": float(np.mean(iters)),
     "n_train": len(train), "n_test": len(test)}, indent=2))
print("saved oof_cat_tuned.npy, test_cat_tuned.npy, cat_retrain_meta.json")
