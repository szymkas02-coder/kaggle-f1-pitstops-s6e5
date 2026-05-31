# CLAUDE.md — Kaggle S6E5 "Predicting F1 Pit Stops"

## How to work with me on this project (READ FIRST)

This project is **as much about learning as about leaderboard score.** The user
(Szymon) is here to understand ML deeply, not just to get a number. Therefore:

- **Always share insights and the "why" behind decisions.** When you choose a
  validation scheme, a feature, a model, or a hyperparameter, explain *why* that
  choice over the alternatives, and what you expect it to do. Surface trade-offs.
- **Describe every model architecture and what each parameter means.** When you
  introduce or tune a model (LightGBM, XGBoost, CatBoost, a neural net, RealMLP,
  etc.), explain the architecture in plain terms and annotate each hyperparameter:
  what it controls, which direction over/under-fits, and why you set the value you
  did. Don't dump a `params` dict without explanation.
- Prefer honest, CV-driven reasoning over chasing the public leaderboard. When a
  change helps or hurts, say so with the number and explain the mechanism.
- It's fine to be wrong out loud — show the diagnosis when something doesn't work
  (e.g. the feature-engineering ablation below). The reasoning is the lesson.
- **Never overwrite `LEARNING.md` — only append.** Add new insights/decisions at
  the end of the file (newest at the bottom). Preserve all existing content.

## Competition facts
- Comp ref: `playground-series-s6e5`. Deadline **2026-05-31 23:59 UTC**.
- Task: **binary classification** — predict `PitNextLap` (does the driver pit on
  the NEXT lap?). Target rate ≈ 0.199 (imbalanced).
- **Metric: ROC-AUC** on predicted probabilities. Submit `id,PitNextLap` floats [0,1].
- Data is synthetically generated from real F1 data — expect occasional artifacts
  (see the `Year`=2023 anomaly in LEARNING.md).

## Environment & tooling
- Python env: conda `geo`. Interpreter: `C:\Users\szymo\anaconda3\envs\geo\python.exe`.
  Has numpy/pandas/sklearn/lightgbm/xgboost/catboost/optuna/seaborn. **torch is
  CPU-only** locally.
- Kaggle CLI: `& "C:\Users\szymo\anaconda3\envs\geo\Scripts\kaggle.exe" <args>`
  (not on global PATH). Set `$env:PYTHONUTF8 = "1"` first to avoid a cp1252 crash
  on non-ASCII output.
- **Use Kaggle GPU/TPU kernels for compute-heavy work**: the NN / RealMLP member
  (local torch can't use GPU) and the big Optuna sweeps. GBDTs run fine locally.

## Project layout
- `data/playground-series-s6e5/` — train.csv (439140×16), test.csv (188165×15),
  sample_submission.csv.
- `src/` — eda.py, baseline_lgbm.py, features.py, model_lgbm_fe.py, ablation.py.
- `eda_outputs/` — EDA figures + eda_summary.txt.
- `submissions/` — submission CSVs (named with their OOF AUC) + saved OOF .npy.
- `LEARNING.md` — running log of insights/decisions from each session.

## Validation scheme (the foundation)
`StratifiedGroupKFold(n_splits=5)` grouped by `(Race, Year, Driver)`. Rationale:
consecutive laps of the same driver in the same race are highly correlated; a
row-wise split would leak that adjacency and inflate CV. Grouping keeps each
driver-race together. Stratified preserves the ~20% positive rate per fold.
**Established CV↔LB relationship: LB ≈ CV + 0.0009 → trust CV for model selection.**

## Current best
- **3-way blend** (rank-weighted): tuned XGB 0.75 + entity-embedding NN 0.15 +
  tuned LGBM 0.10. **OOF AUC 0.95043, public LB 0.95010.**
- Members: Optuna-tuned XGB (OOF 0.95014) + Optuna-tuned LGBM (0.94853) + an
  entity-embedding MLP (0.94329). The NN is weaker solo but decorrelated
  (Spearman 0.944 vs GBDTs' 0.986) → it lifts the blend more than a 4th GBDT would.
- CV↔LB stable at LB ≈ CV − 0.0003 → trust CV for selection.
- Engineered features (lags/rolling/TE) did NOT help — see LEARNING.md.
- Running/TODO: CatBoost Optuna sweep (overnight, kernel s6e5-cat-optuna) → 4th
  member; NN hyperparameter tuning is the other high-leverage move. See LEARNING.md
  (Session 2) for the full play-by-play.

## Target pipeline (north star)
Time/group-aware CV → strong per-family models tuned with Optuna (wide spaces,
100–500 trials) → honest leak-free OOF vectors → simple linear/ridge blend (NOT a
deep GBDT meta-learner) → seed & fold ensembling for diversity → select final by CV,
distrust public LB.
