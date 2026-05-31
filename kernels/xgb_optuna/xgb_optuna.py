"""
S6E5 — XGBoost Optuna sweep (Kaggle GPU kernel, resumable).

Why GPU here (vs CPU for LightGBM): XGBoost's `device="cuda"` gives a genuine
large speedup for histogram tree building, so each trial is much faster on GPU.
We therefore run trials SEQUENTIALLY (one CUDA context; parallel trials would
contend on the single GPU) but get many trials done via per-trial speed.

Same CV as every other model: StratifiedGroupKFold grouped by Race|Year|Driver,
so the OOF vector blends honestly with the LightGBM OOF.

Resumable: Optuna study persists to SQLite in /kaggle/working (saved as output);
re-running continues the same search.
"""
import os, time, json, warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import optuna

SEED, N_FOLDS = 42, 5
N_TRIALS = int(os.environ.get("N_TRIALS", "500"))   # upper bound; time-stop ends it
TIME_BUDGET_S = int(os.environ.get("TIME_BUDGET_S", str(8 * 3600)))  # < 9h cap
STUDY_NAME = "xgb_s6e5"
DEVICE = os.environ.get("XGB_DEVICE", "cuda")        # "cpu" for local dry run


def _find_data() -> Path:
    candidates = [Path("/kaggle/input/playground-series-s6e5")]
    kin = Path("/kaggle/input")
    if kin.exists():
        candidates += [p.parent for p in kin.glob("**/train.csv")]
    candidates.append(Path(__file__).resolve().parents[2] / "data" / "playground-series-s6e5")
    for c in candidates:
        if (c / "train.csv").exists():
            return c
    listing = [str(p) for p in kin.glob("*")] if kin.exists() else "(/kaggle/input missing)"
    raise FileNotFoundError(f"train.csv not found. /kaggle/input contents: {listing}")

DATA = _find_data()
print("Using DATA dir:", DATA, "| device:", DEVICE)
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")

TARGET, ID = "PitNextLap", "id"
CAT_COLS = ["Driver", "Compound", "Race"]

train = pd.read_csv(DATA / "train.csv")
features = [c for c in train.columns if c not in (ID, TARGET)]
for c in CAT_COLS:
    train[c] = train[c].astype("category")

X, y = train[features], train[TARGET].astype(int)
groups = (train["Race"].astype(str) + "|" + train["Year"].astype(str)
          + "|" + train["Driver"].astype(str))

sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
FOLDS = list(sgkf.split(X, y, groups))


def objective(trial: optuna.Trial) -> float:
    params = dict(
        objective="binary:logistic", eval_metric="auc",
        tree_method="hist", device=DEVICE, enable_categorical=True,
        max_cat_to_onehot=1,
        # ceiling raised to 8000: heavy regularization makes good trials learn
        # slowly and want many trees (dry-run hit the old 5000 cap w/o early stop).
        learning_rate=0.03, n_estimators=8000,
        random_state=SEED, n_jobs=-1,
        # capacity
        max_depth=trial.suggest_int("max_depth", 3, 12),
        # leaf regularization
        min_child_weight=trial.suggest_float("min_child_weight", 1e-2, 50.0, log=True),
        gamma=trial.suggest_float("gamma", 1e-8, 5.0, log=True),  # min split loss
        # stochasticity
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
        colsample_bylevel=trial.suggest_float("colsample_bylevel", 0.4, 1.0),
        # L1/L2 shrinkage
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        max_bin=trial.suggest_int("max_bin", 128, 512),
    )

    oof = np.zeros(len(train))
    best_iters = []
    for tr, va in FOLDS:
        model = xgb.XGBClassifier(**params, early_stopping_rounds=150)
        model.fit(X.iloc[tr], y.iloc[tr],
                  eval_set=[(X.iloc[va], y.iloc[va])], verbose=False)
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        best_iters.append(model.best_iteration)

    auc = roc_auc_score(y, oof)
    trial.set_user_attr("mean_best_iter", float(np.mean(best_iters)))
    return auc


if __name__ == "__main__":
    storage = f"sqlite:///{WORK / (STUDY_NAME + '.db')}"
    sampler = optuna.samplers.TPESampler(seed=SEED, multivariate=True)
    study = optuna.create_study(
        study_name=STUDY_NAME, storage=storage, direction="maximize",
        sampler=sampler, load_if_exists=True,
    )
    if len(study.trials) == 0:
        study.enqueue_trial(dict(
            max_depth=8, min_child_weight=5.0, gamma=1e-8,
            subsample=0.8, colsample_bytree=0.8, colsample_bylevel=1.0,
            reg_alpha=1e-3, reg_lambda=1.0, max_bin=256,
        ))

    t0 = time.time()
    def _stop(study, trial):
        if time.time() - t0 > TIME_BUDGET_S:
            study.stop()

    # n_jobs=1: sequential trials (single GPU). GPU speed per trial is the lever.
    study.optimize(objective, n_trials=N_TRIALS, n_jobs=1,
                   callbacks=[_stop], gc_after_trial=True)

    print("\n==== DONE ====")
    print("n_trials:", len(study.trials))
    print("best AUC:", study.best_value)
    print("best params:", json.dumps(study.best_params, indent=2))
    print("best mean_best_iter:", study.best_trial.user_attrs.get("mean_best_iter"))

    with open(WORK / "best_params.json", "w") as f:
        json.dump({"best_value": study.best_value,
                   "best_params": study.best_params,
                   "mean_best_iter": study.best_trial.user_attrs.get("mean_best_iter"),
                   "n_trials": len(study.trials)}, f, indent=2)
    study.trials_dataframe().to_csv(WORK / "optuna_trials.csv", index=False)
