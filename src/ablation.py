"""
Ablation to find which feature group helps vs hurts.
Variants (all same StratifiedGroupKFold(Race,Year,Driver), same params as baseline):
  A: raw only                       (== baseline, sanity)
  B: raw + target encoding (TE)     (TE on Driver/Race/Compound, fold-safe)
  C: raw + sequence FE (no TE)
  D: raw + sequence FE + TE         (== model_lgbm_fe, sanity)
Prints OOF AUC per variant.
"""
from pathlib import Path
import warnings, sys
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
from features import add_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "playground-series-s6e5"
TARGET, ID = "PitNextLap", "id"
SEED, N_FOLDS = 42, 5
TE_COLS = ["Driver", "Race", "Compound"]
SMOOTH = 20.0
RAW = ["Driver","Compound","Race","Year","PitStop","LapNumber","Stint","TyreLife",
       "Position","LapTime (s)","LapTime_Delta","Cumulative_Degradation",
       "RaceProgress","Position_Change"]
CAT = ["Driver","Compound","Race"]

full = add_features(pd.read_csv(DATA / "train.csv"))
y = full[TARGET].astype(int).values
groups = (full["Race"].astype(str)+"|"+full["Year"].astype(str)+"|"+full["Driver"].astype(str)).values
seq_cols = [c for c in full.columns if c not in RAW + [ID, TARGET]]
for c in CAT:
    full[c] = full[c].astype("category")
prior = y.mean()

params = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=255,
              min_child_samples=100, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=1.0, n_estimators=4000,
              random_state=SEED, n_jobs=-1, verbose=-1)

def run(use_seq, use_te, label):
    feats = list(RAW) + (seq_cols if use_seq else [])
    te_feats = [f"te_{c}" for c in TE_COLS] if use_te else []
    feats = feats + te_feats
    oof = np.zeros(len(full))
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for tr, va in sgkf.split(full, y, groups):
        Xtr, Xva = full.iloc[tr].copy(), full.iloc[va].copy()
        if use_te:
            td = full.iloc[tr]
            for c, fc in zip(TE_COLS, te_feats):
                s = td.groupby(c, observed=True)[TARGET].agg(["mean","count"])
                enc = (s["mean"]*s["count"]+prior*SMOOTH)/(s["count"]+SMOOTH)
                Xtr[fc] = td[c].astype(object).map(enc).astype(float).fillna(prior).values
                Xva[fc] = full.iloc[va][c].astype(object).map(enc).astype(float).fillna(prior).values
        m = lgb.LGBMClassifier(**params)
        m.fit(Xtr[feats], y[tr], eval_set=[(Xva[feats], y[va])], eval_metric="auc",
              callbacks=[lgb.early_stopping(150, verbose=False)], categorical_feature=CAT)
        oof[va] = m.predict_proba(Xva[feats])[:,1]
    auc = roc_auc_score(y, oof)
    print(f"{label:32s} OOF AUC = {auc:.5f}", flush=True)
    return auc

print("running ablation...\n", flush=True)
run(False, False, "A: raw only")
run(False, True,  "B: raw + TE")
run(True,  False, "C: raw + sequence FE")
run(True,  True,  "D: raw + seq FE + TE")
