"""
S6E5 baseline: LightGBM, raw features, StratifiedGroupKFold grouped by
(Race, Year, Driver) to avoid intra-stint adjacency leakage.
Reports OOF AUC and writes a submission.
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "playground-series-s6e5"
SUB = ROOT / "submissions"; SUB.mkdir(exist_ok=True)

TARGET, ID = "PitNextLap", "id"
SEED, N_FOLDS = 42, 5

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")

cat_cols = ["Driver", "Compound", "Race"]
features = [c for c in train.columns if c not in [ID, TARGET]]

# encode categoricals as pandas 'category' (LightGBM native handling)
for c in cat_cols:
    train[c] = train[c].astype("category")
    test[c] = pd.Categorical(test[c], categories=train[c].cat.categories)

X, y = train[features], train[TARGET].astype(int)
Xtest = test[features]

# group = unique driver-race-year identity; keeps each driver's laps in one fold
groups = (train["Race"].astype(str) + "|" + train["Year"].astype(str)
          + "|" + train["Driver"].astype(str))

params = dict(
    objective="binary", metric="auc", learning_rate=0.03,
    num_leaves=255, min_child_samples=100, subsample=0.8,
    subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    n_estimators=3000, random_state=SEED, n_jobs=-1, verbose=-1,
)

oof = np.zeros(len(train))
test_pred = np.zeros(len(test))
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

for fold, (tr, va) in enumerate(sgkf.split(X, y, groups)):
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X.iloc[tr], y.iloc[tr],
        eval_set=[(X.iloc[va], y.iloc[va])],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(0)],
        categorical_feature=cat_cols,
    )
    oof[va] = model.predict_proba(X.iloc[va])[:, 1]
    test_pred += model.predict_proba(Xtest)[:, 1] / N_FOLDS
    auc = roc_auc_score(y.iloc[va], oof[va])
    print(f"fold {fold}: AUC={auc:.5f}  best_iter={model.best_iteration_}")

oof_auc = roc_auc_score(y, oof)
print(f"\nOOF AUC: {oof_auc:.5f}")

# feature importance
imp = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
print("\nfeature importance (last fold):")
print(imp.to_string())

sub = pd.DataFrame({ID: test[ID], TARGET: test_pred})
out = SUB / f"baseline_lgbm_oof{oof_auc:.5f}.csv"
sub.to_csv(out, index=False)
np.save(SUB / "oof_baseline_lgbm.npy", oof)
print(f"\nwrote {out}")
