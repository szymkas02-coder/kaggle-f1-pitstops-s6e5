# LEARNING.md — insights & decisions log

A running journal of *what we did, what we learned, and why*. Newest session on top.

---

## Session 1 — 2026-05-29

### Goal
Set up the S6E5 "Predicting F1 Pit Stops" competition end-to-end: connect to
Kaggle, understand the problem, build an honest baseline, and start toward a
competitive GBDT + stacking pipeline. Learning is a first-class goal.

### What the competition is
- **Binary classification**: predict `PitNextLap` (will the driver pit next lap?).
- **Metric: ROC-AUC.** AUC measures ranking quality — the probability that a random
  positive is scored above a random negative. Key consequence: **only the *order*
  of predictions matters, not their calibration.** So we submit probabilities, and
  blending models that rank well is what counts.
- Target is imbalanced (~20% pit). For AUC, imbalance is less of a problem than for
  accuracy (AUC is threshold-free), but it still affects how models split.

### Validation scheme — the most important decision
We chose `StratifiedGroupKFold` grouped by `(Race, Year, Driver)`.
- **Why grouped?** Each row is one driver-lap. Lap N and lap N+1 of the same driver
  share tyre age, position, degradation — they're almost the same data point. If
  those land in different folds, the model "sees the answer" via the near-duplicate
  and CV looks better than reality (leakage → optimistic CV). Grouping by
  driver-race keeps a driver's whole race in ONE fold.
- **Why stratified?** Keeps the ~20% positive rate equal across folds, so each
  fold's AUC is comparable and stable.
- **Validation paid off**: our grouped CV (0.94497) came out *just below* the public
  LB (0.94582). The LB being ~0.0009 *higher* (not lower) means our CV is honest —
  no leak inflating it. **Lesson: a trustworthy CV that slightly under-reads the LB
  is exactly what you want; now we can trust CV to pick models and ignore LB noise.**

### Baseline model — LightGBM
- **What it is**: LightGBM is a gradient-boosted decision tree (GBDT) ensemble. It
  builds trees one after another, each new tree correcting the *residual errors* of
  the ensemble so far (gradient boosting). "Light" = it grows trees leaf-wise (splits
  the single leaf that most reduces loss) and bins continuous features into
  histograms for speed.
- **Why it's the right baseline here**: the data is tabular with strong nonlinear,
  interaction-heavy signal (e.g. pit-rate is an inverted-U in RaceProgress). GBDTs
  handle that natively, need no scaling, tolerate outliers, and handle missing values
  and high-cardinality categoricals (887 drivers) directly.
- **Key parameters explained** (these recur, so learn them once):
  - `objective="binary"`, `metric="auc"` — train for binary classification, watch AUC.
  - `learning_rate=0.03` — how much each new tree contributes. Smaller = slower but
    more accurate learning (needs more trees). The classic accuracy/speed knob.
  - `n_estimators=3000` + **early stopping (150)** — allow up to 3000 trees but stop
    when validation AUC hasn't improved for 150 rounds. This auto-tunes tree count.
  - `num_leaves=255` — max leaves per tree = model *complexity/capacity*. Higher =
    can fit more complex patterns but overfits more. (LightGBM's main capacity dial,
    more so than depth.)
  - `min_child_samples=100` — min rows in a leaf. Higher = more regularization
    (won't carve tiny over-specific leaves).
  - `subsample=0.8` (+`subsample_freq=1`) — each tree trains on a random 80% of rows
    (bagging) → reduces variance/overfit.
  - `colsample_bytree=0.8` — each tree sees a random 80% of features → decorrelates
    trees, helps generalization.
  - `reg_lambda=1.0` — L2 penalty on leaf weights → shrinks predictions, regularizes.
- **Result**: OOF AUC 0.94497 → LB 0.94582. Most important feature by far: `Driver`.

### Feature engineering — IT DID NOT HELP (the key lesson of the day)
We added 71 features: within-stint lags (1/2/3 laps), rolling mean/std/max (3/5),
EWMA, diffs, and interactions — plus fold-safe smoothed target encoding of
Driver/Race/Compound. **CV got WORSE, not better.**

Ablation (each variant, same CV):
| Variant | OOF AUC | Read |
|---|---|---|
| raw only | **0.94507** | baseline |
| raw + target encoding | 0.94503 | TE redundant (~no change) |
| raw + sequence FE | 0.94249 | sequence features HURT (−0.0026) |
| raw + seq FE + TE | 0.94329 | combined, still worse |

**Why this happened (the insight):**
1. **Target encoding was redundant.** LightGBM already handles `Driver`/`Race` as
   native categoricals (it can split on category subsets directly). Adding a
   target-encoded numeric copy gave the model a noisier version of info it already
   had → no gain, slight variance.
2. **The sequence features were net noise.** 71 mostly-weak columns *dilute* the few
   strong raw signals: the tree's random feature sampling (`colsample_bytree`) now
   often picks useless columns, and split-gain gets spread thin. Evidence: with FE,
   `best_iteration` dropped from ~640 to ~460 — early stopping fired sooner because
   validation degraded faster (overfitting the train folds).
3. **Synthetic data caveat.** The data is generated, so engineered "physics" features
   (degradation slope, stint trajectory) may not carry the real-world signal we'd
   expect — the generator may not preserve those relationships.

**Lessons:**
- *More features ≠ better.* Always verify a feature group against CV; be ready to
  throw it away. This is exactly the "distrust additions until CV confirms" discipline.
- *Don't duplicate what the model already does well* (native categoricals vs TE).
- Next time, do a **feature-selection pass** (importance / null-importance /
  permutation) and add features in small, tested batches — not 71 at once.

### `Year` is a data artifact to watch
Pit rate by year: 2022≈0.27, 2024≈0.30, 2025≈0.28, but **2023 = 0.0096** (basically
never). That's not racing physics — it's a synthetic-generation artifact. A model can
"cheat" by learning 2023→no-pit. It generalizes within this dataset (test has the
same artifact, no drift) so it's not harmful here, but it's a reminder that on
synthetic data, strong-looking signals can be generator quirks, not real structure.

### Landscape (from public notebooks)
Top of the LB (~0.9545, very compressed — top ~30 within 0.0002) is reached by
**blending**: GBDT family (CatBoost/LightGBM/XGBoost/HistGBM) + a **RealMLP / neural
net** for diversity, combined with a simple blender. Confirms our north-star plan and
that the win comes from *model diversity + careful blending*, not exotic features.

### Where we stopped / next steps
- Current best = raw-feature LightGBM, OOF 0.94507 / LB 0.94582.
- **Next**: tune LightGBM with Optuna (wide space) to push the single model; then add
  XGBoost + CatBoost as diverse base learners (each Optuna-tuned), produce honest OOF
  vectors, and blend with a simple linear/ridge meta-model. Add a RealMLP/NN member
  on **Kaggle GPU**. Pick the final ensemble by CV.
- Open question to resolve: is there ANY feature that helps? Run a proper
  null-importance selection rather than abandoning FE entirely.

---

## Session 2 — 2026-05-30

### Goal
Push the single LightGBM with Optuna, and start building model diversity for the
blend (add XGBoost). Run the heavy LGBM sweep on Kaggle.

### Compute decision: LGBM Optuna on Kaggle CPU (not GPU) — and WHY
- "Optuna on GPU" is a misnomer: Optuna only orchestrates the search; what matters
  is whether the model inside each trial uses GPU.
- LightGBM-GPU accelerates *histogram building*, which only pays off on wide/large
  data. Our data is 439K rows × ~15 features = small & narrow → LGBM-GPU is usually
  same-speed-or-slower than CPU (kernel-launch overhead dominates, and Kaggle gives
  few CPU cores). So we ran the LGBM sweep on **Kaggle CPU with 2 parallel trials**,
  resumable via a SQLite Optuna study. We reserve GPU for XGBoost (real speedup) and
  the future NN (huge speedup — dense matmul is what GPUs are for).

### LGBM Optuna sweep (kernel: szymonkapiski/s6e5-lgbm-optuna)
- Wide space over the regularization/capacity knobs: num_leaves, max_depth,
  min_child_samples, min_child_weight, min_split_gain, subsample, colsample_bytree,
  reg_alpha, reg_lambda, max_bin. LR fixed at 0.03 + early stopping (tree count
  auto-tuned per trial so Optuna spends budget on shape, not n_estimators).
- TPESampler(multivariate=True) so it learns param *interactions* (e.g. high
  num_leaves only good WITH strong reg), seeded by enqueuing the baseline params.
- **Early signal (dry run):** a single random TPE draw hit OOF **0.94738**
  (+0.0020 vs 0.94507 baseline) by regularizing HARD: num_leaves 255→88,
  colsample 0.8→0.43, subsample 0.8→0.58, reg_alpha 0.001→2.9. Diagnosis: the
  **baseline was overfitting** — with few strong features (Driver dominates), big
  255-leaf trees carve over-specific splits; simpler, more decorrelated trees
  generalize better. (One trial ≠ confirmed; trust only after the full sweep.)
- Infra lesson: first kernel push ERRORed — `/kaggle/input/<comp>` wasn't where I
  assumed. Fix: glob `/kaggle/input/**/train.csv` to locate data robustly and fail
  loudly with a dir listing if absent. Owner slug is `szymonkapiski` (not the stale
  `szymkas02-coder` in the skill doc). Kernel wall cap is **9h** → set 8h time-stop.

### XGBoost baseline — second base learner for diversity
- Mirrors the LGBM CV exactly (same folds) for apples-to-apples OOF. XGB differs by
  growing trees **level-wise** (balanced) vs LGBM's leaf-wise, and partitions native
  categoricals differently → decorrelated errors.
- **OOF AUC 0.94518** — essentially tied with LGBM (0.94497), achieved differently.
  Equally-good-but-different is exactly what a blend needs.

### Blending works — the key insight of the session
- OOF correlation LGBM↔XGB: Pearson 0.992, **Spearman (rank) 0.984**. Spearman is
  the one that matters because AUC only cares about rank order. 0.984 is high but
  NOT 1.0 — that ~1.6% rank disagreement is exploitable diversity.
- **50/50 rank-average blend OOF = 0.94564**, beating both singles (+0.00046 over
  the better one) with ZERO tuning. Mechanism: averaging cancels the *independent*
  part of each model's errors while reinforcing shared signal; lower correlation →
  more cancellation → bigger gain. Used **rank**-averaging (not prob-averaging) to
  sidestep XGB/LGBM calibration-scale mismatch — for AUC, ranks are the currency.
- Confirms the north star: the points are in *diverse models + simple blending*,
  not exotic features.

### Infra: mid-run visibility into Kaggle sweeps
- Q: can we read best params WHILE a sweep runs? For **batch (script) kernels: no**
  — Kaggle doesn't expose the streamed log or working-dir output via the API until
  the kernel COMMITS (we verified: `kernels_logs` and `kernels output` both return
  empty mid-run). The browser console DOES stream live, but the API is blind.
- Fix for FUTURE sweeps: a periodic checkpoint callback that uploads the Optuna
  SQLite `.db` to a **Kaggle Dataset** every ~10 trials (needs enable_internet:true;
  this comp allows it for kernels). Then the partial, resumable study is
  downloadable anytime → read best-so-far params + trials_dataframe + param
  importance. Reusable helper: `kernels/_shared/study_checkpoint.py`. Note Kaggle
  kernels are single-file, so the helper must be INLINED into each kernel script
  (or attached as a utility source) — siblings aren't auto-imported.

### Optuna results — tuned single models (both sweeps converged ~90/40 trials)
- **XGB best (Trial 71): OOF 0.95014** — depth=12, min_child_weight=2.09, gamma=0.009,
  subsample=0.96, colsample_bytree=0.58, colsample_bylevel=0.89, reg_alpha=9.41,
  reg_lambda=0.39, max_bin=446. GPU let it run ~91 trials vs LGBM's ~41 on CPU in
  the same wall-clock — the predicted GPU payoff for XGB.
- **LGBM best (Trial 27): OOF 0.94853** — num_leaves=199, max_depth=8,
  min_child_samples=37, min_child_weight=0.67, colsample_bytree=0.42, reg_alpha=2.40,
  reg_lambda=0.005, max_bin=464. Regularizes via heavy COLUMN subsampling (0.42),
  not L2 (~0). XGB instead used heavy L1 (9.4) + col-subsample. Same goal, different
  levers → that's the diversity.
- Both retrained locally → reproduced 0.94853 / 0.95014 to 5 dp. Our local CV is
  a faithful mirror of the Kaggle sweep, so OOF vectors are trustworthy.

### Blending the two GBDTs — small gain, big lesson
- Weighted rank-blend search: best at **w_xgb=0.82 → OOF 0.95022** (only +0.00008
  over XGB alone). Logistic stack 0.95019 (≈ same, independent cross-check).
- **50/50 blend = 0.94996 — WORSE than XGB alone (0.95014)!** Naive equal-weighting
  drags the strong model toward the weak one. Lesson: with unequal members, weights
  matter; equal-weight is NOT safe. The search correctly down-weighted LGBM.
- Why the gain is tiny: LGBM↔XGB are highly correlated (Spearman ~0.984) AND unequal
  → little independent error to cancel. 2-GBDT headroom is nearly exhausted. This is
  exactly why we need a MORE DECORRELATED member (CatBoost; ultimately an NN).

### Submitted: LB 0.94582 → 0.94991 (+0.0041)
- Blend submission scored **0.94991** public LB (was 0.94582 baseline).
- CV↔LB relationship FLIPPED: was LB=CV+0.0009, now LB=CV−0.0003 (0.95022 CV vs
  0.94991 LB). Not dangerous overfit — gap is tiny and CV is leak-free; the original
  +0.0009 was just the public subset being slightly easy for the baseline, and that
  free margin compresses as we optimize. CV and LB now agree to 0.0003 → CV is
  tightly trustworthy; keep selecting by CV.

### Where we stopped / next steps
- **CatBoost GPU sweep RUNNING on Kaggle** (kernel s6e5-cat-optuna, GPU, with inlined
  DB-checkpoint → uploads study to dataset s6e5-cat-study every 10 trials for mid-run
  peeking). LGBM/XGB sweeps stopped (params harvested). Best artifacts saved:
  oof_lgbm_tuned.npy, oof_xgb_tuned.npy (+ test_*). Current best OOF 0.95022 / LB
  0.94991.
- Next: when CatBoost commits, add its OOF as a 3rd blend member (expect a bigger
  gain than XGB gave, if it's more decorrelated); re-fit the weighted/stacked blend
  over all 3; submit. Then (time/learning permitting) a RealMLP/NN on GPU or TPU for
  the biggest diversity jump. ~1 day to deadline (2026-05-31 23:59 UTC) — prioritize
  banking blend improvements on the board. Select final by CV.

### Entity-embedding MLP — the diverse member (the payoff)
- Built an MLP with entity embeddings for Driver(887)/Race(26)/Compound(5)/Year(4):
  each category level -> learned dense vector (dim ~min(50,(n+1)//2)). Numeric feats
  clipped to [1%,99%] quantiles then standardized (raw cols have huge outliers,
  e.g. LapTime_Delta +/-2400, that would dominate NN gradients). MLP 256-128-64 with
  BatchNorm+ReLU+Dropout(0.3)+emb-dropout(0.1), AdamW lr=2e-3, cosine, BCE, early
  stop on fold AUC. Same StratifiedGroupKFold CV. Ran on Kaggle GPU.
- **Infra gotcha:** P100 session threw `CUDA error: no kernel image is available`
  (Kaggle's bundled torch built for a different GPU arch). Fix: switch accelerator
  to **T4x2** in the browser (Turing sm_75 is reliably supported) and Save&Run All.
  CLI 2.1.2 metadata has no GPU-type field (it's a function arg `acc`), so a CLI
  re-push would reset to P100 — must run from browser to keep T4x2.
- **NN solo OOF = 0.94329** — untuned, below the GBDTs (XGB 0.95014) BUT the point
  is decorrelation: Spearman NN<->XGB = **0.944** vs GBDT<->GBDT = **0.986**. ~4pts
  more independent.
- **3-way blend (rank-weighted) OOF = 0.95043** at weights LGBM 0.10 / XGB 0.75 /
  NN 0.15. The NN gets 15% weight DESPITE being weakest solo — the search keeps it
  for independence; LGBM squeezed to 10% (redundant w/ XGB + weaker). Gain over the
  2-way ceiling (+0.00021) is ~2.6x the gain XGB-into-LGBM gave (+0.00008). Logistic
  stack (3) = 0.95028 (rank-weighting beat it for AUC).
- **Submitted -> LB 0.95010** (from 0.94991). CV->LB gap stable at -0.0003 again, so
  CV remains a faithful predictor. Lesson reinforced: a weaker-but-decorrelated member
  beats a stronger-but-redundant one for blending.

### Score progression
- Baseline LGBM: OOF 0.94507 / LB 0.94582
- Tuned LGBM+XGB blend: OOF 0.95022 / LB 0.94991
- 3-way + NN blend: **OOF 0.95043 / LB 0.95010**  <- current best

### Still TODO (see memory: catboost-optuna-todo)
- CatBoost Optuna sweep (stopped early for GPU) — kernels/cat_optuna v2 ready to
  re-push; add as 4th member. NN hyperparameter tuning (LR/dropout/hidden/embed dims)
  is promising given how strong it was untuned, but GPU-expensive (~25-30 min/trial)
  — only worth it if blend keeps gaining. Decide CatBoost-vs-NN-tune by remaining
  GPU quota + time.

---

## Session 3 — 2026-05-31 (deadline day)

### Goal
Finish the outstanding CatBoost member and bank a final 4-way blend before the
23:59 UTC deadline. Then decide what's next.

### CatBoost sweep finished → tuned 4th member
- The overnight CatBoost Optuna GPU sweep (kernel s6e5-cat-optuna) **completed: 45
  trials, best OOF 0.94900** (Trial 27: depth=8, l2_leaf_reg=8.25,
  random_strength=0.34, bagging_temperature=0.17, border_count=227; mean best_iter
  ~2929 of 3000 → it used almost the full budget).
- **Where CatBoost lands among singles:** XGB 0.95014 > **CAT 0.94899** > LGBM 0.94853
  > NN 0.94329. So CatBoost is the 2nd-best single model — and crucially a *different*
  tree family (oblivious/symmetric trees + ordered boosting).

### Compute lesson: retrain on Kaggle GPU, not the laptop
- First tried retraining CatBoost locally to get its OOF — CatBoost CPU on 439K×15,
  3000 iters × 5 folds was projected at **1.5–3 h** (no early-stop relief: best_iter
  ~2929). Killed it. CatBoost's ordered boosting is compute-heavy → GPU is the right
  tool. Built a tiny **retrain-only GPU kernel** (s6e5-cat-retrain) that just refits
  Trial-27 params over the same 5 folds and saves `oof_cat_tuned.npy` + `test_*`.
  It finished in minutes and reproduced **OOF 0.94899** (≡ the sweep's 0.94900,
  mean best_iter 2906). Split of labor: heavy training → Kaggle GPU; the blend (rank
  -averaging + a weight search) is instant → stays local.

### CatBoost is the more decorrelated GBDT — and the optimizer proved it
- Spearman (rank) OOF correlations: **CAT↔XGB = 0.978 vs LGBM↔XGB = 0.986.** CatBoost
  is genuinely *more independent* of XGB than LGBM is (oblivious trees + ordered
  boosting → different errors), exactly as hypothesized. NN remains most decorrelated
  (~0.943 with all).
- 4-way convex weight search (Nelder-Mead on ranks, multi-start) landed at
  **XGB 0.616 / CAT 0.258 / NN 0.110 / LGBM 0.016 → OOF 0.95062** (+0.00019 over the
  3-way 0.95043). The telling move: it **promoted CatBoost to 0.258 and crushed LGBM
  to ~0.016**. CatBoost beats LGBM as the secondary GBDT on BOTH axes — stronger
  (0.94899>0.94853) AND more decorrelated (0.978<0.986) — so LGBM became nearly
  redundant. Logistic stack (4) = 0.95046 (rank-blend beat it again, as before).
- Lesson reinforced (3rd time): for a blend, **a stronger-AND-more-decorrelated member
  displaces a weaker-redundant one.** Diversity is a measurable axis (Spearman), not a
  vibe — and the weight optimizer reads it correctly.

### Submitted → LB 0.95025 (from 0.95010)
- 4-way blend OOF 0.95062 → **public LB 0.95025**. CV↔LB gap = −0.00037, dead-on the
  established −0.0003. **CV called the improvement before submission — validation
  discipline paid off once more.** This is our final S6E5 entry.

### Score progression (final)
- Baseline LGBM: OOF 0.94507 / LB 0.94582
- Tuned LGBM+XGB blend: OOF 0.95022 / LB 0.94991
- 3-way + NN blend: OOF 0.95043 / LB 0.95010
- **4-way + CatBoost blend: OOF 0.95062 / LB 0.95025**  ← FINAL

### Standing & decision to pivot
- ~944/2932 (~top 32%) on a ~2-day effort. Top-5% isn't reachable in the hours left,
  and marginal *learning* per hour is now low (blend near its diversity ceiling).
- **Pivoting to the ROGII — Wellbore Geology Prediction (Featured, ~2 months)** comp
  for the next project — a richer learning vehicle that plays to Szymon's
  geophysics/atmospheric background, with REAL (not synthetic) data so domain feature
  engineering should finally pay. Started in a SEPARATE folder/session; carry-over
  context saved to memory (rogii-wellbore-next-project). Targets there: a Kaggle
  Competitions medal (bronze ≈ top 10% = the ambitious aim; silver = stretch) +
  portfolio/LinkedIn artifact + learning; the $50k prize treated as irrelevant.
- CV crux for ROGII noted up front: **group by WELL (not row-wise)** — depth-adjacency
  leaks like S6E5's intra-stint lap adjacency, only worse (wells = thousands of
  autocorrelated depth rows). Build that grouped CV before any model.
