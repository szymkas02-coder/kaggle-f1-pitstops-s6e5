"""
S6E5 — LightGBM Optuna sweep (Kaggle CPU kernel, parallel + resumable).

Goal: push the single best raw-feature LightGBM beyond the 0.94507 OOF baseline
by tuning the regularization / capacity knobs over a wide space, scored with the
EXACT same CV as the baseline (StratifiedGroupKFold grouped by Race|Year|Driver).

Why CPU and not GPU: the data is 439K rows x ~15 features — small & narrow.
LightGBM-GPU accelerates histogram building, which only pays off on wide/large
data; here it's typically same-speed-or-slower than CPU. The win on Kaggle is the
free persistent machine + parallel trials, not the GPU. (We save GPU for the NN.)

Resumability: the Optuna study persists to a SQLite DB inside /kaggle/working,
which is saved as kernel output. Re-running the kernel (or running with version
output attached) continues the same study instead of starting over.
"""
import os, time, json, warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import optuna

# ----------------------------- config -----------------------------
SEED, N_FOLDS = 42, 5
# ~8 min/trial on 4 cores; 2 parallel -> ~4 min wall/trial. The TIME_BUDGET is the
# real governor (Kaggle kernels hard-cap at 9h), so we set N_TRIALS high and let the
# 8h time-stop end the run cleanly with results saved, leaving ~1h margin for kernel
# startup + output save (~120 trials expected).
N_TRIALS = int(os.environ.get("N_TRIALS", "500"))   # upper bound; time-stop ends it
N_JOBS_OPTUNA = int(os.environ.get("N_JOBS_OPTUNA", "2"))  # parallel trials
TIME_BUDGET_S = int(os.environ.get("TIME_BUDGET_S", str(8 * 3600)))  # safety stop
STUDY_NAME = "lgbm_s6e5"

# Locate train.csv robustly: Kaggle mounts competition data under /kaggle/input/<x>
# but the exact subdir can vary, so search for it. Fall back to the local repo path
# for dry runs. Fail loudly with diagnostics if nothing is found.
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
print("Using DATA dir:", DATA)
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")

TARGET, ID = "PitNextLap", "id"
CAT_COLS = ["Driver", "Compound", "Race"]

# ----------------------------- data -------------------------------
train = pd.read_csv(DATA / "train.csv")
features = [c for c in train.columns if c not in (ID, TARGET)]
for c in CAT_COLS:
    train[c] = train[c].astype("category")

X, y = train[features], train[TARGET].astype(int)
groups = (train["Race"].astype(str) + "|" + train["Year"].astype(str)
          + "|" + train["Driver"].astype(str))

# Precompute the 5 fold splits ONCE so every trial is scored on identical folds
# (apples-to-apples; Optuna must only see param effects, not fold randomness).
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
FOLDS = list(sgkf.split(X, y, groups))


# --------------------------- objective ----------------------------
def objective(trial: optuna.Trial) -> float:
    params = dict(
        objective="binary",
        metric="auc",
        # fixed low LR + early stopping: tree COUNT is auto-tuned per trial,
        # so Optuna spends its budget on the shape/regularization knobs, not n_est.
        learning_rate=0.03,
        n_estimators=4000,
        random_state=SEED,
        n_jobs=2,            # threads PER trial (2 trials x 2 threads ~ 4 cores)
        verbose=-1,
        # --- capacity ---
        # num_leaves: max leaves per tree = LightGBM's main capacity dial.
        #   higher -> fits more complex interactions but overfits faster.
        num_leaves=trial.suggest_int("num_leaves", 31, 511, log=True),
        # max_depth: cap on tree depth. -1 = unlimited (leaf-wise). Bounding it
        #   curbs the deep, narrow over-specific branches leaf-wise growth can make.
        max_depth=trial.suggest_int("max_depth", 4, 16),
        # --- leaf-level regularization ---
        # min_child_samples: min rows in a leaf. higher -> smoother, less overfit.
        min_child_samples=trial.suggest_int("min_child_samples", 20, 400, log=True),
        # min_child_weight (min_sum_hessian): min "confidence mass" in a leaf;
        #   another anti-overfit floor, complementary to min_child_samples.
        min_child_weight=trial.suggest_float("min_child_weight", 1e-3, 10.0, log=True),
        # min_split_gain: minimum loss reduction to make a split. higher -> prunes
        #   marginal splits -> simpler trees.
        min_split_gain=trial.suggest_float("min_split_gain", 1e-8, 1.0, log=True),
        # --- stochasticity (decorrelates trees, reduces variance) ---
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        subsample_freq=1,
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
        # --- explicit L1/L2 shrinkage on leaf weights ---
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        # max_bin: histogram resolution. more bins -> finer splits (slightly more
        #   capacity + slower); fewer -> more regularization.
        max_bin=trial.suggest_int("max_bin", 127, 511),
    )

    oof = np.zeros(len(train))
    best_iters = []
    for tr, va in FOLDS:
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X.iloc[tr], y.iloc[tr],
            eval_set=[(X.iloc[va], y.iloc[va])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(150, verbose=False),
                       lgb.log_evaluation(0)],
            categorical_feature=CAT_COLS,
        )
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        best_iters.append(model.best_iteration_)

    auc = roc_auc_score(y, oof)
    trial.set_user_attr("mean_best_iter", float(np.mean(best_iters)))
    return auc


# ----------------------------- run --------------------------------
if __name__ == "__main__":
    storage = f"sqlite:///{WORK / (STUDY_NAME + '.db')}"
    # TPESampler = Bayesian-ish: models which params produce high AUC and samples
    # promising regions. multivariate=True lets it learn param INTERACTIONS
    # (e.g. high num_leaves only good with strong reg) instead of tuning each alone.
    sampler = optuna.samplers.TPESampler(seed=SEED, multivariate=True)
    study = optuna.create_study(
        study_name=STUDY_NAME, storage=storage, direction="maximize",
        sampler=sampler, load_if_exists=True,
    )

    # Seed the search with our known-good baseline so TPE starts from a strong
    # point and never reports "best" worse than what we already have.
    if len(study.trials) == 0:
        study.enqueue_trial(dict(
            num_leaves=255, max_depth=12, min_child_samples=100,
            min_child_weight=1e-3, min_split_gain=1e-8,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=1e-3, reg_lambda=1.0, max_bin=255,
        ))

    t0 = time.time()
    def _stop(study, trial):
        if time.time() - t0 > TIME_BUDGET_S:
            study.stop()

    study.optimize(objective, n_trials=N_TRIALS, n_jobs=N_JOBS_OPTUNA,
                   callbacks=[_stop], gc_after_trial=True)

    print("\n==== DONE ====")
    print("n_trials:", len(study.trials))
    print("best AUC:", study.best_value)
    print("best params:", json.dumps(study.best_params, indent=2))
    print("best mean_best_iter:", study.best_trial.user_attrs.get("mean_best_iter"))

    # Persist results as kernel output for download.
    with open(WORK / "best_params.json", "w") as f:
        json.dump({"best_value": study.best_value,
                   "best_params": study.best_params,
                   "mean_best_iter": study.best_trial.user_attrs.get("mean_best_iter"),
                   "n_trials": len(study.trials)}, f, indent=2)
    study.trials_dataframe().to_csv(WORK / "optuna_trials.csv", index=False)
