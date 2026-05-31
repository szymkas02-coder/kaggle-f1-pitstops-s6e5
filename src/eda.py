"""
S6E5 Predicting F1 Pit Stops — EDA.
Analytical companion to the "Circuit Strategy Maps" reference notebook.
Saves figures + a text summary to ../eda_outputs/.
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="white", context="notebook")
plt.rcParams.update({
    "figure.facecolor": "#f7f7f4", "axes.facecolor": "#f7f7f4",
    "axes.edgecolor": "#1f2933", "axes.titleweight": "bold",
})

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "playground-series-s6e5"
OUT = ROOT / "eda_outputs"
OUT.mkdir(exist_ok=True)

TARGET, ID = "PitNextLap", "id"
compound_colors = {"SOFT": "#df2935", "MEDIUM": "#f5c542", "HARD": "#e8edf2",
                   "INTERMEDIATE": "#2a9d8f", "WET": "#277da1"}

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")

lines = []
def log(s=""):
    print(s); lines.append(str(s))

log("=" * 70)
log(f"train: {train.shape}   test: {test.shape}")
log(f"target rate: {train[TARGET].mean():.5f}  (pos={int(train[TARGET].sum())})")
log("")

# ---- dtypes / cardinality ----
log("--- columns: dtype | nunique | n_missing (train) ---")
for c in train.columns:
    log(f"  {c:25s} {str(train[c].dtype):10s} nuniq={train[c].nunique():>6}  miss={train[c].isna().sum():>6}")
log("")
log("--- missing in test ---")
for c in test.columns:
    m = test[c].isna().sum()
    if m: log(f"  {c}: {m}")
log("")

num_cols = train.select_dtypes("number").columns.drop([ID, TARGET], errors="ignore").tolist()
cat_cols = [c for c in train.columns if c not in num_cols + [ID, TARGET]]
log(f"numeric features ({len(num_cols)}): {num_cols}")
log(f"categorical features ({len(cat_cols)}): {cat_cols}")
log("")

# ---- numeric describe ----
log("--- numeric describe (train) ---")
log(train[num_cols].describe().T.to_string())
log("")

# ---- train vs test drift on numerics (means) ----
log("--- train vs test mean (drift check) ---")
for c in num_cols:
    if c in test.columns:
        log(f"  {c:25s} train={train[c].mean():12.4f}  test={test[c].mean():12.4f}")
log("")

# ---- categorical pit rates ----
for c in ["Compound", "Stint", "Year"]:
    g = train.groupby(c, observed=True)[TARGET].agg(["mean", "count"]).sort_values("mean", ascending=False)
    log(f"--- pit rate by {c} ---")
    log(g.to_string())
    log("")

# ---- Race coverage train vs test ----
tr_races, te_races = set(train["Race"].unique()), set(test["Race"].unique())
log(f"races: train={len(tr_races)} test={len(te_races)} "
    f"only_in_test={te_races - tr_races} only_in_train={tr_races - te_races}")
tr_drv, te_drv = set(train["Driver"].unique()), set(test["Driver"].unique())
log(f"drivers: train={len(tr_drv)} test={len(te_drv)} "
    f"test_unseen_drivers={len(te_drv - tr_drv)}")
log("")

# ---- correlation of numerics with target ----
corr = train[num_cols + [TARGET]].corr()[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)
log("--- |corr| with target (numeric) ---")
log(corr.to_string())
log("")

# ============ FIGURES ============
# 1. Target balance + compound/stint/race
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
cr = train.groupby("Compound", observed=True)[TARGET].mean().sort_values(ascending=False)
sns.barplot(x=cr.index, y=cr.values, ax=axes[0],
            palette=[compound_colors.get(x, "#999") for x in cr.index])
axes[0].set_title("Pit rate by compound"); axes[0].set_ylabel("PitNextLap rate")
sr = train.groupby("Stint", observed=True)[TARGET].mean().reset_index()
sns.lineplot(data=sr, x="Stint", y=TARGET, marker="o", ax=axes[1], color="#1c7293")
axes[1].set_title("Pit rate by stint")
rr = train.groupby("Race", observed=True)[TARGET].mean().sort_values(ascending=False).head(12)
sns.barplot(x=rr.values, y=rr.index, ax=axes[2], color="#f78154")
axes[2].set_title("Highest pit-rate races"); axes[2].set_xlabel("PitNextLap rate")
plt.tight_layout(); plt.savefig(OUT / "01_categorical_pit_rates.png", dpi=110); plt.close()

# 2. Pit rate vs RaceProgress / TyreLife / Position
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, col, bins in [(axes[0], "RaceProgress", 40), (axes[1], "TyreLife", 40), (axes[2], "Position", None)]:
    d = train[[col, TARGET]].dropna()
    if bins:
        d["b"] = pd.cut(d[col], bins)
        g = d.groupby("b", observed=True)[TARGET].mean()
        ax.plot([iv.mid for iv in g.index], g.values, color="#b80c09")
    else:
        g = d.groupby(col, observed=True)[TARGET].mean()
        ax.plot(g.index, g.values, marker="o", ms=3, color="#b80c09")
    ax.set_title(f"Pit rate vs {col}"); ax.set_xlabel(col); ax.set_ylabel("PitNextLap rate")
plt.tight_layout(); plt.savefig(OUT / "02_pitrate_vs_numeric.png", dpi=110); plt.close()

# 3. Numeric distributions train vs test
fig, axes = plt.subplots(2, 4, figsize=(18, 8)); axes = axes.ravel()
for i, c in enumerate(num_cols[:8]):
    ax = axes[i]
    ax.hist(train[c].dropna(), bins=60, density=True, alpha=0.5, label="train", color="#1c7293")
    if c in test.columns:
        ax.hist(test[c].dropna(), bins=60, density=True, alpha=0.5, label="test", color="#f78154")
    ax.set_title(c); ax.legend(fontsize=8)
for j in range(len(num_cols[:8]), len(axes)): axes[j].axis("off")
plt.tight_layout(); plt.savefig(OUT / "03_train_test_distributions.png", dpi=110); plt.close()

# 4. Correlation heatmap
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(train[num_cols + [TARGET]].corr(), annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, ax=ax, cbar_kws={"shrink": .8})
ax.set_title("Numeric correlation (incl. target)")
plt.tight_layout(); plt.savefig(OUT / "04_correlation_heatmap.png", dpi=110); plt.close()

(OUT / "eda_summary.txt").write_text("\n".join(lines), encoding="utf-8")
log("Saved figures + eda_summary.txt to eda_outputs/")
