"""Compare radio feature sets and message-pooling methods, and draw the report figures.

Every set is scored with the race-grouped 5-fold CV (5 seeds) and the temporal split
(2018-23 -> 2024-25) from train_models.py. The best SBERT and emotion pooling are chosen
on grouped CV MAE only (averaged over both models); the temporal test is reported for
every set but never used to choose.

Writes results/feature_sets.csv, results/fig_feature_sets.png, results/fig_pooling.png
and results/fig_coverage.png.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

import train_models as tm

SBERT = {"mean": "data/sbert_feats.csv", "max": "data/sbert_max_feats.csv",
         "mean+max": "data/sbert_meanmax_feats.csv", "late-weighted": "data/sbert_late_feats.csv",
         "concat": "data/sbert_concat_feats.csv"}
EMOTION = {"mean": "data/emotion_feats.csv", "max": "data/emotion_max_feats.csv",
           "mean+max": "data/emotion_meanmax_feats.csv"}
BLUE, ORANGE, GREEN, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"


def add_extra(df, path, tag):
    """Left-join a driver-race feature file, columns renamed `tag:col`; no radio -> 0."""
    ex = pd.read_csv(path)
    ex = ex.rename(columns={c: f"{tag}:{c}" for c in ex.columns if c not in tm.KEYS})
    cols = [c for c in ex.columns if c not in tm.KEYS]
    df = df.merge(ex, on=tm.KEYS, how="left")
    df[cols] = df[cols].fillna(0)
    return df, cols


def temporal(df, feats):
    tr, te = df["season"] <= 2023, df["season"] >= 2024
    rows = []
    for name, m in tm.models(0).items():
        for set_name, cols in feats.items():
            m.fit(df.loc[tr, cols], df.loc[tr, "finish_position"])
            pred = m.predict(df.loc[te, cols])
            rows.append({"model": name, "features": set_name,
                         "temporal_mae": mean_absolute_error(df.loc[te, "finish_position"], pred),
                         "temporal_spearman": spearmanr(df.loc[te, "finish_position"],
                                                        pred).statistic})
    return pd.DataFrame(rows)


def summarise(cv):
    """CV mean/std per set, plus the paired difference to baseline over the same folds."""
    piv = cv.pivot_table(index=["seed", "fold", "model"], columns="features", values="mae")
    delta = piv.sub(piv["baseline"], axis=0)
    out = cv.groupby(["model", "features"]).mae.agg(cv_mae="mean", cv_std="std")
    out["delta_vs_baseline"] = delta.groupby("model").mean().stack()
    out["delta_std"] = delta.groupby("model").std().stack()
    out["share_folds_better"] = (delta < 0).groupby("model").mean().stack()
    return out.reset_index()


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7)
    ax.set_axisbelow(True)


def fig_feature_sets(res, path):
    sets = {"baseline": BLUE, "+keyword": ORANGE, "+SBERT": GREEN, "+keyword +SBERT": YELLOW}
    fig, ax = plt.subplots(figsize=(3.4, 2.4), dpi=200)
    models, w = ["gbm", "ridge"], 0.2
    for i, (fs, color) in enumerate(sets.items()):
        r = res.set_index(["model", "features"]).loc[[(m, fs) for m in models]]
        x = np.arange(len(models)) + (i - 1.5) * w
        ax.bar(x, r["cv_mae"], w * 0.92, yerr=r["cv_std"], color=color, label=fs, capsize=2,
               error_kw={"lw": 0.8, "ecolor": "#555"})
    ax.set_xticks(range(len(models)), ["Gradient boosting", "Ridge"])
    ax.set_ylabel("MAE (positions)", fontsize=8)
    ax.grid(axis="y", lw=0.4, alpha=0.4)
    style(ax)
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_pooling(res, order, path):
    fig, ax = plt.subplots(figsize=(6.0, 0.26 * len(order) + 0.9), dpi=200)
    y = np.arange(len(order))
    for off, (model, color, label) in zip((-0.15, 0.15), [("gbm", BLUE, "Gradient boosting"),
                                                          ("ridge", ORANGE, "Ridge")]):
        r = res[res.model == model].set_index("features").loc[order]
        ax.errorbar(r["delta_vs_baseline"], y + off, xerr=r["delta_std"], fmt="o", ms=3,
                    color=color, elinewidth=0.8, capsize=1.5, label=label)
    ax.axvline(0, color="#555", lw=0.8)
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set_xlabel("MAE change vs baseline (positions; negative is better)", fontsize=7)
    ax.grid(axis="x", lw=0.4, alpha=0.4)
    style(ax)
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_coverage(table_path, path):
    """Radio coverage by grid slot, over all starters in races that have any radio."""
    t = pd.read_csv(table_path)
    t = t[t.groupby(["season", "round"]).has_radio.transform("max") == 1]
    labels = ["1–3", "4–6", "7–10", "11–15", "16+"]
    g = t.groupby(pd.cut(t.grid, [0, 3, 6, 10, 15, 99], labels=labels), observed=True)
    panels = [(g.has_radio.mean() * 100, "Driver-races with radio (%)", "{:.0f}"),
              (g.n_msgs.mean(), "Messages per driver-race", "{:.1f}")]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.8), dpi=200)
    for ax, (vals, ylabel, fmt) in zip(axes, panels):
        bars = ax.bar(labels, vals.values, 0.7, color=BLUE)
        ax.bar_label(bars, [fmt.format(v) for v in vals.values], fontsize=5.5, padding=1)
        ax.set_ylabel(ylabel, fontsize=6.5)
        ax.set_xlabel("Grid position", fontsize=6.5)
        ax.set_ylim(0, vals.max() * 1.15)
        ax.grid(axis="y", lw=0.4, alpha=0.4)
        style(ax)
        ax.tick_params(labelsize=5.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="data/model_table.csv")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    df, keyword = tm.load(args.table, [], False)
    sbert, emo = {}, {}
    for pool, path in SBERT.items():
        df, sbert[pool] = add_extra(df, path, f"sbert-{pool}")
    for pool, path in EMOTION.items():
        df, emo[pool] = add_extra(df, path, f"emotion-{pool}")
    B = tm.BASE
    feats = {"baseline": B, "+keyword": B + keyword,
             **{f"+SBERT {p}": B + c for p, c in sbert.items()},
             **{f"+emotion {p}": B + c for p, c in emo.items()},
             "+keyword +SBERT": B + keyword + sbert["mean"]}
    print(f"{len(df)} driver-races, {df.race_key.nunique()} races, {len(feats)} feature sets")
    cv = tm.grouped_cv(df, feats)

    # choose pooling on CV only, averaged over both models
    by_set = cv.groupby("features").mae.mean()
    best_s = min(sbert, key=lambda p: by_set[f"+SBERT {p}"])
    best_e = min(emo, key=lambda p: by_set[f"+emotion {p}"])
    combo = f"+keyword +SBERT {best_s} +emotion {best_e}"
    print(f"best on CV: SBERT {best_s}, emotion {best_e}")
    feats[combo] = B + keyword + sbert[best_s] + emo[best_e]
    cv = pd.concat([cv, tm.grouped_cv(df, {combo: feats[combo]})])  # same seeded folds

    res = summarise(cv).merge(temporal(df, feats), on=["model", "features"])
    order = list(feats)
    res["features"] = pd.Categorical(res["features"], order)
    res = res.sort_values(["model", "features"])
    res["features"] = res["features"].astype(str)
    res.to_csv(out / "feature_sets.csv", index=False)
    with pd.option_context("display.width", 200):
        print(res.round(3).to_string(index=False))

    fig_feature_sets(res.replace({"features": {"+SBERT mean": "+SBERT"}}),
                     out / "fig_feature_sets.png")
    fig_pooling(res, order[1:], out / "fig_pooling.png")
    fig_coverage(args.table, out / "fig_coverage.png")
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
