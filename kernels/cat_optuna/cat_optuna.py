"""
S6E5 — CatBoost Optuna sweep (Kaggle GPU kernel, resumable + mid-run peekable).

Why CatBoost as the 3rd base learner (diversity, not redundancy):
- Ordered boosting: each row's gradient uses a model trained only on rows BEFORE
  it in a random permutation -> removes the "prediction shift" target leakage the
  other GBDTs have. Different bias -> decorrelated errors.
- Ordered target statistics for categoricals (leak-free, built into split finding)
  + automatic category COMBINATIONS. Driver dominates here, so this may extract
  that signal differently than LGBM/XGB.
- Symmetric (oblivious) trees: every node at a depth shares the same split ->
  strong regularizer, very different tree shape.

GPU: CatBoost has top-tier GPU support (task_type="GPU"); ordered boosting is
compute-heavy so GPU gives a big speedup. Sequential trials (single GPU).

Mid-run visibility: every 10 trials we upload the SQLite study to a Kaggle Dataset
(needs enable_internet:true) so the partial study can be downloaded & inspected.
"""
import os, json, time, shutil, warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier, Pool
import optuna

SEED, N_FOLDS = 42, 5
N_TRIALS = int(os.environ.get("N_TRIALS", "500"))
TIME_BUDGET_S = int(os.environ.get("TIME_BUDGET_S", str(8 * 3600)))  # < 9h cap
STUDY_NAME = "cat_s6e5"
DEVICE = os.environ.get("CAT_TASK_TYPE", "GPU")     # "CPU" for local dry run
CKPT_DATASET = "szymonkapiski/s6e5-cat-study"        # mid-run study upload target
CKPT_EVERY = 3                                        # peek within ~25 min


def _find_data() -> Path:
    candidates = [Path("/kaggle/input/playground-series-s6e5")]
    kin = Path("/kaggle/input")
    if kin.exists():
        candidates += [p.parent for p in kin.glob("**/train.csv")]
    candidates.append(Path(__file__).resolve().parents[2] / "data" / "playground-series-s6e5")
    for c in candidates:
        if (c / "train.csv").exists():
            return c
    listing = [str(p) for p in kin.glob("*")] if kin.exists() else "(missing)"
    raise FileNotFoundError(f"train.csv not found. /kaggle/input: {listing}")

DATA = _find_data()
print("Using DATA dir:", DATA, "| task_type:", DEVICE)
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")

TARGET, ID = "PitNextLap", "id"
CAT_COLS = ["Driver", "Compound", "Race"]

train = pd.read_csv(DATA / "train.csv")
features = [c for c in train.columns if c not in (ID, TARGET)]
# CatBoost wants categoricals as str (no NaN) and the column indices passed in.
for c in CAT_COLS:
    train[c] = train[c].astype(str)
cat_idx = [features.index(c) for c in CAT_COLS]

X, y = train[features], train[TARGET].astype(int)
groups = (train["Race"].astype(str) + "|" + train["Year"].astype(str)
          + "|" + train["Driver"].astype(str))
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
FOLDS = list(sgkf.split(X, y, groups))


def objective(trial: optuna.Trial) -> float:
    params = dict(
        loss_function="Logloss", eval_metric="AUC",
        task_type=DEVICE, devices="0",
        # 3000 iters @ LR 0.05 (was 6000 @ 0.03): ~same total learning, ~2x faster
        # per trial -> more trials in the 8h budget. Our other GBDTs converged ~1-1.5k
        # rounds, so 3000 is ample headroom with early stopping.
        iterations=3000, learning_rate=0.05,
        random_seed=SEED, verbose=0, allow_writing_files=False,
        # depth: oblivious-tree depth = capacity. Oblivious trees DOUBLE in size per
        # level, so depth 8 is already very expressive and far faster than 10 on GPU.
        depth=trial.suggest_int("depth", 4, 8),
        # l2_leaf_reg: L2 on leaf values = primary CatBoost regularizer.
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
        # random_strength: noise added to split scores -> fights overfitting early.
        random_strength=trial.suggest_float("random_strength", 1e-3, 10.0, log=True),
        # bagging_temperature: Bayesian bootstrap intensity (row weighting variance).
        bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 5.0),
        # border_count: numeric feature binning resolution (like max_bin).
        border_count=trial.suggest_int("border_count", 64, 254),
    )
    oof = np.zeros(len(train)); best_iters = []
    for tr, va in FOLDS:
        tr_pool = Pool(X.iloc[tr], y.iloc[tr], cat_features=cat_idx)
        va_pool = Pool(X.iloc[va], y.iloc[va], cat_features=cat_idx)
        m = CatBoostClassifier(**params)
        m.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=150, verbose=0)
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        best_iters.append(m.get_best_iteration())
    auc = roc_auc_score(y, oof)
    trial.set_user_attr("mean_best_iter", float(np.mean(best_iters)))
    return auc


# ----- mid-run checkpoint: upload study .db to a Kaggle Dataset every N trials -----
def make_ckpt(db_path):
    out = Path(db_path).parent / "_ckpt"; out.mkdir(exist_ok=True)
    api = None
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate()
    except Exception as e:
        print(f"[ckpt] disabled: {e}")
    def _cb(study, trial):
        if api is None:
            return
        n = len([t for t in study.trials if t.state.name == "COMPLETE"])
        if n == 0 or n % CKPT_EVERY != 0:
            return
        try:
            shutil.copy2(db_path, out / Path(db_path).name)
            (out / "best_params.json").write_text(json.dumps(
                {"best_value": study.best_value, "best_params": study.best_params,
                 "n_complete": n}, indent=2))
            (out / "dataset-metadata.json").write_text(json.dumps(
                {"title": "s6e5-cat-study", "id": CKPT_DATASET,
                 "licenses": [{"name": "CC0-1.0"}]}, indent=2))
            try:
                api.dataset_create_version(str(out), version_notes=f"t{n}",
                                           dir_mode="zip", quiet=True)
            except Exception:
                api.dataset_create_new(str(out), dir_mode="zip", quiet=True,
                                       public=False)
            print(f"[ckpt] uploaded at {n} trials, best={study.best_value:.5f}")
        except Exception as e:
            print(f"[ckpt] skipped: {e}")
    return _cb


if __name__ == "__main__":
    db = WORK / (STUDY_NAME + ".db")
    storage = f"sqlite:///{db}"
    sampler = optuna.samplers.TPESampler(seed=SEED, multivariate=True)
    study = optuna.create_study(study_name=STUDY_NAME, storage=storage,
                                direction="maximize", sampler=sampler,
                                load_if_exists=True)
    if len(study.trials) == 0:
        study.enqueue_trial(dict(depth=6, l2_leaf_reg=3.0, random_strength=1.0,
                                 bagging_temperature=1.0, border_count=254))

    t0 = time.time()
    def _stop(study, trial):
        if time.time() - t0 > TIME_BUDGET_S:
            study.stop()

    study.optimize(objective, n_trials=N_TRIALS, n_jobs=1,
                   callbacks=[make_ckpt(db), _stop], gc_after_trial=True)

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
