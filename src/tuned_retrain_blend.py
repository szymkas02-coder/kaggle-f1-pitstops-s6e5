"""
Retrain tuned LGBM (Optuna Trial 27, OOF 0.94853) and tuned XGB (Trial 71,
OOF 0.95014) with the EXACT same StratifiedGroupKFold CV, save honest OOF +
test predictions, then search the best weighted blend (and a logistic stack)
over the two OOF vectors. AUC only cares about rank, so we evaluate on ranks.
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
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
for c in cat_cols:
    train[c] = train[c].astype("category")
    test[c] = pd.Categorical(test[c], categories=train[c].cat.categories)

X, y = train[features], train[TARGET].astype(int)
Xtest = test[features]
groups = (train["Race"].astype(str) + "|" + train["Year"].astype(str)
          + "|" + train["Driver"].astype(str))
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
FOLDS = list(sgkf.split(X, y, groups))

# ---- tuned params (from Kaggle Optuna sweeps) ----
LGBM_P = dict(
    objective="binary", metric="auc", learning_rate=0.03, n_estimators=6000,
    num_leaves=199, max_depth=8, min_child_samples=37,
    min_child_weight=0.6743093145463042, min_split_gain=0.0007878672967133892,
    subsample=0.8237686873480885, subsample_freq=1,
    colsample_bytree=0.4235957970173588, reg_alpha=2.398586520619672,
    reg_lambda=0.005343403153486469, max_bin=464,
    random_state=SEED, n_jobs=-1, verbose=-1,
)
XGB_P = dict(
    objective="binary:logistic", eval_metric="auc", tree_method="hist",
    device="cpu", enable_categorical=True, max_cat_to_onehot=1,
    learning_rate=0.03, n_estimators=8000,
    max_depth=12, min_child_weight=2.0872115025078797, gamma=0.008563645110329353,
    subsample=0.9631436843496379, colsample_bytree=0.5770362891288037,
    colsample_bylevel=0.8879866634845637, reg_alpha=9.41036322282701,
    reg_lambda=0.39328904173582313, max_bin=446,
    random_state=SEED, n_jobs=-1,
)


def run_lgbm():
    oof = np.zeros(len(train)); tp = np.zeros(len(test))
    for tr, va in FOLDS:
        m = lgb.LGBMClassifier(**LGBM_P)
        m.fit(X.iloc[tr], y.iloc[tr], eval_set=[(X.iloc[va], y.iloc[va])],
              eval_metric="auc",
              callbacks=[lgb.early_stopping(150, verbose=False),
                         lgb.log_evaluation(0)], categorical_feature=cat_cols)
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        tp += m.predict_proba(Xtest)[:, 1] / N_FOLDS
    return oof, tp


def run_xgb():
    oof = np.zeros(len(train)); tp = np.zeros(len(test))
    for tr, va in FOLDS:
        m = xgb.XGBClassifier(**XGB_P, early_stopping_rounds=150)
        m.fit(X.iloc[tr], y.iloc[tr], eval_set=[(X.iloc[va], y.iloc[va])],
              verbose=False)
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        tp += m.predict_proba(Xtest)[:, 1] / N_FOLDS
    return oof, tp


print("training tuned LGBM...")
oof_l, tp_l = run_lgbm()
auc_l = roc_auc_score(y, oof_l)
print(f"  LGBM tuned OOF AUC: {auc_l:.5f}")

print("training tuned XGB...")
oof_x, tp_x = run_xgb()
auc_x = roc_auc_score(y, oof_x)
print(f"  XGB tuned OOF AUC: {auc_x:.5f}")

np.save(SUB / "oof_lgbm_tuned.npy", oof_l)
np.save(SUB / "oof_xgb_tuned.npy", oof_x)
np.save(SUB / "test_lgbm_tuned.npy", tp_l)
np.save(SUB / "test_xgb_tuned.npy", tp_x)

# ---------- weighted blend search (on ranks; AUC is rank-only) ----------
rl, rx = rankdata(oof_l), rankdata(oof_x)
print("\n--- weighted rank-blend search (w = XGB weight) ---")
best_w, best_auc = None, -1
for w in np.linspace(0, 1, 51):
    blend = (1 - w) * rl + w * rx
    a = roc_auc_score(y, blend)
    if a > best_auc:
        best_auc, best_w = a, w
print(f"best weighted blend: w_xgb={best_w:.2f} -> AUC {best_auc:.5f}")
print(f"  (50/50 baseline: {roc_auc_score(y,(rl+rx)/2):.5f})")

# ---------- logistic stack (OOF-fit, leak-aware via fold reuse) ----------
# Fit a tiny logistic regression on the two OOF columns to learn the optimal
# combination; evaluate it out-of-fold so it stays honest.
Z = np.column_stack([oof_l, oof_x])
stack_oof = np.zeros(len(train))
for tr, va in FOLDS:
    lr = LogisticRegression(C=1.0, max_iter=1000)
    lr.fit(Z[tr], y.iloc[tr])
    stack_oof[va] = lr.predict_proba(Z[va])[:, 1]
print(f"logistic stack OOF AUC: {roc_auc_score(y, stack_oof):.5f}")

# ---------- write blended test submission (best weighted) ----------
rtl, rtx = rankdata(tp_l), rankdata(tp_x)
test_blend = (1 - best_w) * rtl + best_w * rtx
test_blend = (test_blend - test_blend.min()) / (test_blend.max() - test_blend.min())
sub = pd.DataFrame({ID: test[ID], TARGET: test_blend})
out = SUB / f"blend_lgbm_xgb_oof{best_auc:.5f}.csv"
sub.to_csv(out, index=False)
print(f"\nwrote {out}")
