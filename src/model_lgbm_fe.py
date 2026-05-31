"""
LightGBM with engineered features + fold-safe target encoding.
Same StratifiedGroupKFold(Race,Year,Driver) as baseline -> comparable OOF AUC.
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

from features import add_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "playground-series-s6e5"
SUB = ROOT / "submissions"
TARGET, ID = "PitNextLap", "id"
SEED, N_FOLDS = 42, 5
TE_COLS = ["Driver", "Race", "Compound"]   # target-encode these
SMOOTH = 20.0

train = add_features(pd.read_csv(DATA / "train.csv"))
test = add_features(pd.read_csv(DATA / "test.csv"))

# preserve original id order for test output
test = test.sort_values(ID).reset_index(drop=True)

y = train[TARGET].astype(int).values
groups = (train["Race"].astype(str) + "|" + train["Year"].astype(str)
          + "|" + train["Driver"].astype(str)).values

drop = [ID, TARGET]
base_features = [c for c in train.columns if c not in drop]

# LightGBM-native categoricals (kept in addition to their target-encoded versions)
cat_cols = ["Driver", "Compound", "Race"]
for c in cat_cols:
    train[c] = train[c].astype("category")
    test[c] = pd.Categorical(test[c], categories=train[c].cat.categories)

te_features = [f"te_{c}" for c in TE_COLS]
features = base_features + te_features

oof = np.zeros(len(train))
test_pred = np.zeros(len(test))
prior = y.mean()

sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
for fold, (tr, va) in enumerate(sgkf.split(train, y, groups)):
    Xtr = train.iloc[tr].copy(); Xva = train.iloc[va].copy(); Xte = test.copy()
    ytr = y[tr]

    # fold-safe smoothed target encoding (fit only on this fold's train rows)
    tr_df = train.iloc[tr]
    for c, fc in zip(TE_COLS, te_features):
        stats = tr_df.groupby(c, observed=True)[TARGET].agg(["mean", "count"])
        enc = (stats["mean"] * stats["count"] + prior * SMOOTH) / (stats["count"] + SMOOTH)
        Xtr[fc] = tr_df[c].astype(object).map(enc).astype(float).fillna(prior).values
        Xva[fc] = train.iloc[va][c].astype(object).map(enc).astype(float).fillna(prior).values
        Xte[fc] = test[c].astype(object).map(enc).astype(float).fillna(prior).values

    params = dict(objective="binary", metric="auc", learning_rate=0.03,
                  num_leaves=255, min_child_samples=100, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                  n_estimators=4000, random_state=SEED, n_jobs=-1, verbose=-1)
    model = lgb.LGBMClassifier(**params)
    model.fit(Xtr[features], ytr,
              eval_set=[(Xva[features], y[va])], eval_metric="auc",
              callbacks=[lgb.early_stopping(150, verbose=False)],
              categorical_feature=cat_cols)
    oof[va] = model.predict_proba(Xva[features])[:, 1]
    test_pred += model.predict_proba(Xte[features])[:, 1] / N_FOLDS
    print(f"fold {fold}: AUC={roc_auc_score(y[va], oof[va]):.5f} best_iter={model.best_iteration_}")

oof_auc = roc_auc_score(y, oof)
print(f"\nOOF AUC: {oof_auc:.5f}")

imp = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
print("\ntop 20 features:")
print(imp.head(20).to_string())

sub = pd.DataFrame({ID: test[ID], TARGET: test_pred})
out = SUB / f"lgbm_fe_oof{oof_auc:.5f}.csv"
sub.to_csv(out, index=False)
np.save(SUB / "oof_lgbm_fe.npy", oof)
print(f"\nwrote {out}")
