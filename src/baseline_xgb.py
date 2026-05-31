"""
S6E5 baseline: XGBoost, raw features, SAME CV as the LightGBM baseline
(StratifiedGroupKFold grouped by Race|Year|Driver). Purpose: a second, diverse
GBDT base learner for the blend. We mirror the LGBM setup exactly so the OOF
vectors are apples-to-apples and we can read XGB-vs-LGBM diversity honestly.

Why XGBoost adds value next to LightGBM:
- Level-wise (depth-wise) tree growth vs LightGBM's leaf-wise -> balanced trees,
  different inductive bias -> decorrelated errors -> better blend.
- Native categorical support (enable_categorical) partitions categories
  differently than LightGBM. Driver is the dominant feature, so this matters.
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "playground-series-s6e5"
SUB = ROOT / "submissions"; SUB.mkdir(exist_ok=True)

TARGET, ID = "PitNextLap", "id"
SEED, N_FOLDS = 42, 5

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")

cat_cols = ["Driver", "Compound", "Race"]
features = [c for c in train.columns if c not in (ID, TARGET)]

# XGBoost reads pandas 'category' dtype when enable_categorical=True.
for c in cat_cols:
    train[c] = train[c].astype("category")
    test[c] = pd.Categorical(test[c], categories=train[c].cat.categories)

X, y = train[features], train[TARGET].astype(int)
Xtest = test[features]

groups = (train["Race"].astype(str) + "|" + train["Year"].astype(str)
          + "|" + train["Driver"].astype(str))

# Parameter notes (what each knob does; over/underfit direction):
#   tree_method="hist"          histogram splits (fast, needed for categoricals/GPU)
#   max_depth=8                 level-wise depth cap = capacity. higher -> overfit.
#   learning_rate=0.03          per-tree contribution; small = accurate+slow.
#   subsample / colsample_*=0.8 row/feature bagging -> variance reduction.
#   min_child_weight=5          min hessian (confidence mass) per leaf; higher=smoother.
#   reg_lambda / reg_alpha      L2 / L1 leaf-weight shrinkage = explicit regularization.
#   max_cat_to_onehot=1         force partition-based (not one-hot) categorical splits,
#                               appropriate for high-cardinality Driver/Race.
params = dict(
    objective="binary:logistic", eval_metric="auc",
    tree_method="hist", device="cpu", enable_categorical=True,
    max_cat_to_onehot=1,
    learning_rate=0.03, max_depth=8,
    subsample=0.8, colsample_bytree=0.8,
    min_child_weight=5, reg_lambda=1.0, reg_alpha=0.0,
    n_estimators=4000, random_state=SEED, n_jobs=-1,
)

oof = np.zeros(len(train))
test_pred = np.zeros(len(test))
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

for fold, (tr, va) in enumerate(sgkf.split(X, y, groups)):
    model = xgb.XGBClassifier(**params, early_stopping_rounds=150)
    model.fit(
        X.iloc[tr], y.iloc[tr],
        eval_set=[(X.iloc[va], y.iloc[va])],
        verbose=False,
    )
    oof[va] = model.predict_proba(X.iloc[va])[:, 1]
    test_pred += model.predict_proba(Xtest)[:, 1] / N_FOLDS
    auc = roc_auc_score(y.iloc[va], oof[va])
    print(f"fold {fold}: AUC={auc:.5f}  best_iter={model.best_iteration}")

oof_auc = roc_auc_score(y, oof)
print(f"\nOOF AUC: {oof_auc:.5f}")

sub = pd.DataFrame({ID: test[ID], TARGET: test_pred})
out = SUB / f"baseline_xgb_oof{oof_auc:.5f}.csv"
sub.to_csv(out, index=False)
np.save(SUB / "oof_baseline_xgb.npy", oof)
print(f"wrote {out}")
