"""Ridge and gradient boosting for finish position, with and without radio features.

Evaluation: race-grouped 5-fold CV (5 seeds), temporal split (2018-23 -> 2024-25),
and permutation importance on the temporal test set.

    python train_models.py [--extra data/sbert_feats.csv ...]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

KEYS = ["season", "round", "driver_number"]
BASE = ["grid", "quali_position", "pit_lane_start", "team_strength"]
RADIO = ["n_msgs", "mean_words", "max_words", "mean_info_units", "share_complex",
         "share_questions", "share_ack", "share_frustration", "mean_numbers"]


def models(seed):
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
        "gbm": HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05,
                                             max_iter=300, random_state=seed),
    }


def team_strength(df):
    """Constructor's mean grid over all its starters in this and earlier rounds of the season.

    Grid is set before the race, so no race outcome or later race is used.
    """
    g = df.groupby(["season", "constructor_id", "round"])["grid"].agg(["sum", "count"])
    c = g.groupby(level=["season", "constructor_id"]).cumsum()
    ts = (c["sum"] / c["count"]).rename("_ts")
    return df.join(ts, on=["season", "constructor_id", "round"])["_ts"]


def load(table_path, extra_paths, include_no_radio):
    df = pd.read_csv(table_path)
    df["team_strength"] = team_strength(df)  # before filtering: all starters count
    df = df[df["dnf"] == 0].copy()
    if not include_no_radio:
        df = df[df["has_radio"] == 1]
    df["quali_position"] = df["quali_position"].fillna(df["grid"])

    extra_cols = []
    for p in extra_paths or []:
        ex = pd.read_csv(p)
        new = [c for c in ex.columns if c not in KEYS]
        df = df.merge(ex, on=KEYS, how="left")
        extra_cols += new
        print(f"added {len(new)} features from {p}")

    radio = [c for c in RADIO if c in df.columns] + extra_cols
    df[radio] = df[radio].fillna(0)
    df["race_key"] = df["season"].astype(str) + "-" + df["round"].astype(str)
    return df.reset_index(drop=True), radio


def grouped_cv(df, feats, seeds=5, k=5):
    races = df["race_key"].unique()
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        fold_of = dict(zip(rng.permutation(races), np.arange(len(races)) % k))
        fold = df["race_key"].map(fold_of)
        for f in range(k):
            tr, te = fold != f, fold == f
            for name, m in models(seed).items():
                for set_name, cols in feats.items():
                    m.fit(df.loc[tr, cols], df.loc[tr, "finish_position"])
                    pred = m.predict(df.loc[te, cols])
                    rows.append({"seed": seed, "fold": f, "model": name, "features": set_name,
                                 "mae": mean_absolute_error(df.loc[te, "finish_position"], pred)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="data/model_table.csv")
    ap.add_argument("--extra", nargs="*", help="per driver-race feature CSVs")
    ap.add_argument("--include-no-radio", action="store_true",
                    help="keep driver-races with no radio")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    df, radio = load(args.table, args.extra, args.include_no_radio)
    feats = {"baseline": BASE, "baseline+radio": BASE + radio}
    print(f"{len(df)} driver-races, {df.race_key.nunique()} races, "
          f"{len(radio)} radio features")

    cv = grouped_cv(df, feats)
    summ = cv.groupby(["model", "features"]).mae.agg(["mean", "std"]).round(3)
    piv = cv.pivot_table(index=["seed", "fold", "model"], columns="features", values="mae")
    delta = (piv["baseline+radio"] - piv["baseline"]).groupby("model").agg(["mean", "std"])
    print("\ngrouped CV MAE:\n", summ)
    print("\ndelta MAE (+radio - baseline):\n", delta.round(3))

    tr, te = df["season"] <= 2023, df["season"] >= 2024
    temporal = []
    for name, m in models(0).items():
        for set_name, cols in feats.items():
            m.fit(df.loc[tr, cols], df.loc[tr, "finish_position"])
            pred = m.predict(df.loc[te, cols])
            temporal.append({
                "model": name, "features": set_name,
                "mae": mean_absolute_error(df.loc[te, "finish_position"], pred),
                "spearman": spearmanr(df.loc[te, "finish_position"], pred).statistic})
    temporal = pd.DataFrame(temporal)
    print(f"\ntemporal: train 2018-23 ({tr.sum()} rows) -> test 2024-25 ({te.sum()} rows):\n",
          temporal.round(3).to_string(index=False))

    gbm = models(0)["gbm"].fit(df.loc[tr, BASE + radio], df.loc[tr, "finish_position"])
    pi = permutation_importance(gbm, df.loc[te, BASE + radio], df.loc[te, "finish_position"],
                                scoring="neg_mean_absolute_error", n_repeats=20, random_state=0)
    imp = pd.DataFrame({"feature": BASE + radio, "importance": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("importance", ascending=False)
    print("\npermutation importance:\n",
          imp.round(4).to_string(index=False))

    cv.to_csv(f"{args.outdir}/cv_folds.csv", index=False)
    summ.to_csv(f"{args.outdir}/cv_summary.csv")
    temporal.to_csv(f"{args.outdir}/temporal_results.csv", index=False)
    imp.to_csv(f"{args.outdir}/feature_importance.csv", index=False)

    colors = {"baseline": "#2a78d6", "baseline+radio": "#eb6834"}
    fig, ax = plt.subplots(figsize=(3.4, 2.4), dpi=200)
    model_names = list(summ.index.get_level_values(0).unique())
    w = 0.36
    for i, fs in enumerate(feats):
        means = [summ.loc[(mn, fs), "mean"] for mn in model_names]
        stds = [summ.loc[(mn, fs), "std"] for mn in model_names]
        x = np.arange(len(model_names)) + (i - 0.5) * w
        ax.bar(x, means, w * 0.92, yerr=stds, color=colors[fs], label=fs,
               capsize=2, error_kw={"lw": 0.8, "ecolor": "#555"})
    pretty = {"gbm": "Gradient boosting", "ridge": "Ridge"}
    ax.set_xticks(np.arange(len(model_names)), [pretty.get(m, m) for m in model_names])
    ax.set_ylabel("MAE (positions)", fontsize=8)
    ax.tick_params(labelsize=7)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", lw=0.4, alpha=0.4)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=colors[fs], label=fs) for fs in feats],
              fontsize=7, frameon=False, ncol=2, loc="lower center",
              bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(f"{args.outdir}/fig_cv_mae.pdf")
    fig.savefig(f"{args.outdir}/fig_cv_mae.png")
    print(f"\nsaved to {args.outdir}")


if __name__ == "__main__":
    main()
