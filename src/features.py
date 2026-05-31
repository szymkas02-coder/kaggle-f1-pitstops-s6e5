"""
Feature engineering for S6E5. Adapts the 'lags + rolling windows' idea to this
driver-lap structure: sequence features computed WITHIN (Race, Year, Driver, Stint),
plus race-state and stint-trajectory features.

Target encoding is NOT done here (must be fold-safe) — it lives in the model script.
"""
import numpy as np
import pandas as pd

SEQ_KEYS = ["Race", "Year", "Driver", "Stint"]
DRIVER_KEYS = ["Race", "Year", "Driver"]
NUM_FOR_LAG = ["LapTime (s)", "LapTime_Delta", "Cumulative_Degradation",
               "TyreLife", "Position"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # stable order within each stint by LapNumber for lag/rolling
    df = df.sort_values(DRIVER_KEYS + ["Stint", "LapNumber"]).reset_index(drop=True)

    # integer group id for the stint sequence — lets us roll fully vectorized
    gid = df.groupby(SEQ_KEYS, observed=True).ngroup()
    g_stint = df.groupby(gid)
    g_drv = df.groupby(DRIVER_KEYS, observed=True)

    # --- position within stint / race ---
    df["lap_in_stint"] = g_stint.cumcount()                       # 0-based lap index in stint
    df["stint_len_so_far"] = df["lap_in_stint"] + 1
    df["laps_into_race"] = g_drv.cumcount()
    df["race_total_laps"] = g_drv["LapNumber"].transform("max")
    df["laps_remaining"] = df["race_total_laps"] - df["LapNumber"]
    df["frac_stint_vs_race"] = df["TyreLife"] / (df["race_total_laps"] + 1)

    # --- lags & diffs within stint (1,2,3 laps back) ---
    # df is already sorted by stint+LapNumber, so per-group rolling on the
    # shifted column is just a rolling on the index-ordered frame grouped by gid.
    for col in NUM_FOR_LAG:
        for k in (1, 2, 3):
            df[f"{col}_lag{k}"] = g_stint[col].shift(k)
        df[f"{col}_diff1"] = df[col] - df[f"{col}_lag1"]
        df[f"{col}_diff2"] = df[f"{col}_lag1"] - df[f"{col}_lag2"]
        # causal rolling: use the lag1 column (already shifted) and roll within gid
        shifted = df[f"{col}_lag1"]
        for w in (3, 5):
            r = shifted.groupby(gid).rolling(w, min_periods=1)
            df[f"{col}_rollmean{w}"] = r.mean().droplevel(0)
            df[f"{col}_rollstd{w}"] = r.std().droplevel(0)
            df[f"{col}_rollmax{w}"] = r.max().droplevel(0)
        # EWMA on the causal (shifted) series
        df[f"{col}_ewm"] = shifted.groupby(gid).ewm(span=4).mean().droplevel(0)

    # --- degradation slope: how fast lap time is rising over the stint ---
    df["deg_per_lap"] = df["Cumulative_Degradation"] / (df["stint_len_so_far"])
    df["laptime_vs_stint_min"] = df["LapTime (s)"] - g_stint["LapTime (s)"].transform("min")

    # --- interactions ---
    df["tyrelife_x_progress"] = df["TyreLife"] * df["RaceProgress"]
    df["lapnum_x_stint"] = df["LapNumber"] * df["Stint"]
    df["pos_x_progress"] = df["Position"] * df["RaceProgress"]

    return df


if __name__ == "__main__":
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1]
    DATA = ROOT / "data" / "playground-series-s6e5"
    tr = add_features(pd.read_csv(DATA / "train.csv"))
    print("train with features:", tr.shape)
    new = [c for c in tr.columns if c not in
           ["id","Driver","Compound","Race","Year","PitStop","LapNumber","Stint",
            "TyreLife","Position","LapTime (s)","LapTime_Delta",
            "Cumulative_Degradation","RaceProgress","Position_Change","PitNextLap"]]
    print(f"{len(new)} new features:")
    print(new)
