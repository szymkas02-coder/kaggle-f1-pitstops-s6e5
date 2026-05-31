# Predicting F1 Pit Stops, Kaggle Playground S6E5

A clean, **CV-driven** solution to the Kaggle Playground Series S6E5 competition
([*Predicting F1 Pit Stops*](https://www.kaggle.com/competitions/playground-series-s6e5)):
given one row per driver-lap, predict whether the driver **pits on the next lap**.

- **Task:** binary classification (`PitNextLap`, ~20 % positive rate)
- **Metric:** ROC-AUC on predicted probabilities
- **Final model:** a 4-way rank-blend of two Optuna-tuned GBDTs, a CatBoost, and an
  entity-embedding neural net, reaching **OOF AUC 0.95062 / public LB 0.95025**
- **Headline:** every modelling decision was made on a leak-free grouped cross-
  validation, and the public leaderboard tracked it to within ~0.0003 the whole way.

This repo is as much about the **reasoning** as the score. See
[`LEARNING.md`](LEARNING.md) for the full session-by-session journal of what was
tried, what worked, and *why*.

---

## The one decision that mattered most: the CV scheme

Each row is a single driver-lap. Lap *N* and lap *N+1* of the same driver in the same
race share tyre age, track position and degradation, so they are almost the same data
point. A naive row-wise split scatters those near-duplicates across folds, so the model
effectively *sees the answer* through an adjacent training row, giving an optimistic,
lying CV.

The fix:

```python
StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)   # grouped by (Race, Year, Driver)
```

- **Grouped by driver-race**, so a driver's whole race lives in one fold and adjacency
  cannot leak.
- **Stratified**, so it preserves the ~20 % positive rate per fold for stable,
  comparable AUCs.

This paid off concretely: the grouped CV came out *just below* the public LB at every
stage (LB ≈ CV − 0.0003 once tuned), which is exactly the signature of an honest CV.
That let us **select models by CV and ignore LB noise**.

---

## Approach

A textbook "diverse base learners, then a simple blend" ensemble, built deliberately:

1. **Honest grouped CV first** (above), with every metric flowing through it.
2. **Per-family Optuna tuning** with wide search spaces (LightGBM, XGBoost, CatBoost),
   each emitting a full-length, leak-free **out-of-fold (OOF)** prediction vector.
3. **A decorrelated neural net**, an entity-embedding MLP (learned dense vectors for
   Driver/Race/Compound/Year) trained on Kaggle GPU. Weaker solo, but *independent*.
4. **A simple weighted rank-blend** over the OOF vectors (Nelder-Mead on ranks, since
   AUC only cares about order), cross-checked against a logistic stack. No deep
   meta-learner.

### Why rank-blending, and why diversity beats raw strength

AUC depends only on the **rank order** of predictions, so models are blended on ranks
(sidestepping each model's calibration scale). The gain from a blend comes from
*cancelling the independent part of each model's errors*, which means a **weaker but
decorrelated** member can help more than a stronger but redundant one.

The final weights make the point. CatBoost (oblivious trees plus ordered boosting) is
more decorrelated from XGBoost than LightGBM is (Spearman **0.978 vs 0.986**) and
slightly stronger, so the optimizer promoted it and all but dropped LightGBM:

| Model | Solo OOF AUC | Final blend weight |
|---|---|---|
| XGBoost (Optuna)      | 0.95014 | **0.616** |
| CatBoost (Optuna)     | 0.94899 | **0.258** |
| Entity-embedding NN   | 0.94329 | **0.110** |
| LightGBM (Optuna)     | 0.94853 | **0.016** |
| **4-way rank-blend**  | **0.95062** | |

### Score progression

| Stage | OOF AUC | Public LB |
|---|---|---|
| Baseline LightGBM (raw features) | 0.94507 | 0.94582 |
| Tuned LightGBM + XGBoost blend   | 0.95022 | 0.94991 |
| 3-way + NN blend                 | 0.95043 | 0.95010 |
| **4-way + CatBoost blend (final)** | **0.95062** | **0.95025** |

---

## A negative result worth keeping: feature engineering *hurt*

71 engineered features (within-stint lags, rolling mean/std/max, EWMA, diffs,
interactions, smoothed target encoding) made CV **worse** (0.94507 down to 0.94249).
Why:

1. **Target encoding was redundant.** The GBDTs already split on `Driver`/`Race` as
   native categoricals; a TE numeric copy just added noise.
2. **The sequence features were net noise.** They diluted the few strong raw signals;
   `best_iteration` dropped (~640 to ~460), i.e. early stopping fired sooner because
   validation degraded faster (overfitting).
3. **Synthetic-data caveat.** The data is generated, so engineered "physics" features
   may not carry the real-world signal you'd expect.

**Lesson:** more features does not mean better. Verify every feature group against CV
and be ready to throw it away.

---

## Repository layout

```
src/
  eda.py                 # exploratory analysis -> eda_outputs/
  baseline_lgbm.py       # LightGBM baseline (the grouped-CV foundation)
  baseline_xgb.py        # XGBoost baseline (2nd family, for diversity)
  features.py            # feature engineering (the ablation showed it hurts)
  model_lgbm_fe.py       # LightGBM + FE (kept as the negative-result record)
  ablation.py            # feature-group ablation harness
  tuned_retrain_blend.py # retrain Optuna-tuned LGBM+XGB, save OOF, 2-way blend
  blend4_only.py         # FINAL ensemble: load 4 OOF vectors -> optimized 4-way blend
kernels/                 # Kaggle-GPU scripts (Optuna sweeps + retrains + the NN)
  lgbm_optuna/  xgb_optuna/  cat_optuna/  cat_retrain/  nn_mlp/
eda_outputs/             # EDA figures + summary
LEARNING.md              # session-by-session journal of decisions & insights
CLAUDE.md                # project working notes
```

> **Final ensemble is [`src/blend4_only.py`](src/blend4_only.py).** It loads the four
> pre-computed OOF/test vectors and writes the submitted blend. The heavy training
> (Optuna sweeps, CatBoost retrain, the NN) runs on **Kaggle GPU kernels** under
> [`kernels/`](kernels/); the blend itself is instant and runs locally.

## Reproducing

Competition data is **not** included (it belongs to Kaggle). Download it into
`data/playground-series-s6e5/`:

```bash
kaggle competitions download -c playground-series-s6e5 -p data/playground-series-s6e5
```

Then run the base-learner scripts / kernels to regenerate the OOF and test vectors into
`submissions/`, and finally `python src/blend4_only.py` to assemble the blend.

---

## Result

**~944 / 2932 (top ~32 %)** on a ~2-day effort. The point was not the rank, it was a
trustworthy pipeline (honest CV, then tuned diverse learners, then a diversity-aware
blend) whose CV predicted every leaderboard move. The full reasoning lives in
[`LEARNING.md`](LEARNING.md).
