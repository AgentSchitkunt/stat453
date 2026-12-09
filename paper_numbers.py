"""Numbers and figures for report/main.tex that no other script produces.

1. Team-strength leakage: baseline CV/temporal MAE with the old season-mean definition vs the
   leak-free cumulative one.
2. Keyword aggregation ablation: last third of the race, max instead of mean, counts instead of shares.
3. Permutation importance for GBM with keyword + SBERT + emotion features (2024-25 test).
4. Baseline error by starting position, and representative emotion-scored messages.
5. Figures: paired ΔMAE for every feature set (fig_paired.pdf) and joy-quartile residuals by
   race window (fig_joy.pdf).

Run after compare_features.py and radio_signal.py. Writes results/paper_numbers.csv, report/*.pdf.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

import radio_signal as rs
import train_models as tm

KEYS = tm.KEYS
out = {}

# 1. team-strength leakage (same rows, same folds; only the feature definition changes)
df, radio = tm.load("data/model_table.csv", ["data/sbert_feats.csv", "data/emotion_feats.csv"], False)
df["team_strength_old"] = df.groupby(["season", "constructor_id"])["grid"].transform("mean")
OLD = ["grid", "quali_position", "pit_lane_start", "team_strength_old"]
cv = tm.grouped_cv(df, {"old": OLD, "new": tm.BASE})
for (m, f), g in cv.groupby(["model", "features"]).mae:
    out[f"ts_{f}_{m}_cv"] = g.mean()
tr, te = df.season <= 2023, df.season >= 2024
for f, cols in {"old": OLD, "new": tm.BASE}.items():
    for m, mdl in tm.models(0).items():
        p = mdl.fit(df.loc[tr, cols], df.loc[tr, "finish_position"]).predict(df.loc[te, cols])
        out[f"ts_{f}_{m}_temporal"] = mean_absolute_error(df.loc[te, "finish_position"], p)

# 2. keyword aggregation variants
msgs = pd.read_csv("data/radio_messages_clean.csv")
t = {c: pd.to_datetime(msgs[c], utc=True, format="ISO8601") for c in ("ts", "race_start", "race_end")}
msgs["frac"] = (t["ts"] - t["race_start"]) / (t["race_end"] - t["race_start"])
AGG = {"n_msgs": ("id", "count"), "mean_words": ("n_words", "mean"), "max_words": ("n_words", "max"),
       "mean_info_units": ("info_units", "mean"), "share_complex": ("is_complex", "mean"),
       "share_questions": ("is_question", "mean"), "share_ack": ("has_ack", "mean"),
       "share_frustration": ("has_frustration", "mean"), "mean_numbers": ("n_numbers", "mean")}
MAXA = {"n_msgs": ("id", "count"), "max_words": ("n_words", "max"), "max_info_units": ("info_units", "max"),
        "max_numbers": ("n_numbers", "max"), "any_complex": ("is_complex", "max"),
        "any_question": ("is_question", "max"), "any_ack": ("has_ack", "max"),
        "any_frustration": ("has_frustration", "max")}
CNT = {**AGG, **{k: (v[0], "sum") for k, v in AGG.items() if k.startswith("share_")}}
chk = msgs.groupby(KEYS).agg(**AGG).reset_index().merge(df[KEYS + tm.RADIO], on=KEYS, suffixes=("", "_t"))
assert len(chk) == len(df) and all(np.allclose(chk[c], chk[c + "_t"]) for c in tm.RADIO)
variants = {"late": msgs[msgs.frac >= 2 / 3].groupby(KEYS).agg(**AGG),
            "max": msgs.groupby(KEYS).agg(**MAXA), "counts": msgs.groupby(KEYS).agg(**CNT)}
feats = {"baseline": tm.BASE, "mean": tm.BASE + tm.RADIO}
for name, v in variants.items():
    v = v.add_prefix(f"{name}:").reset_index()
    df = df.merge(v, on=KEYS, how="left")
    cols = [c for c in v.columns if c not in KEYS]
    df[cols] = df[cols].fillna(0)
    feats[name] = tm.BASE + cols
out["late_no_msg"] = int((df["late:n_msgs"] == 0).sum())
out["late_msgs"] = int((msgs.frac >= 2 / 3).sum())
cv = tm.grouped_cv(df, feats)
piv = cv.pivot_table(index=["seed", "fold", "model"], columns="features", values="mae")
for f in feats:
    for m, g in cv[cv.features == f].groupby("model").mae:
        out[f"agg_{f}_{m}_cv"], out[f"agg_{f}_{m}_std"] = g.mean(), g.std()
    d = (piv[f] - piv["baseline"]).groupby("model")
    for m, g in d:
        out[f"agg_{f}_{m}_delta"], out[f"agg_{f}_{m}_dstd"] = g.mean(), g.std()

# 3. permutation importance, all radio representations
SB = [c for c in df if c.startswith("sbert_pc")]
EMO = [c for c in df if c.startswith("emo_")]
cols = tm.BASE + tm.RADIO + SB + EMO
gbm = tm.models(0)["gbm"].fit(df.loc[tr, cols], df.loc[tr, "finish_position"])
pi = permutation_importance(gbm, df.loc[te, cols], df.loc[te, "finish_position"],
                            scoring="neg_mean_absolute_error", n_repeats=20, random_state=0)
imp = pd.DataFrame({"feature": cols, "importance": pi.importances_mean, "std": pi.importances_std})
imp.sort_values("importance", ascending=False).to_csv("results/importance_all.csv", index=False)

# 4. baseline error by grid band, residual spread
df["resid"] = rs.oof_residuals(df)
for name, mask in {"top3": df.grid <= 3, "4to6": df.grid.between(4, 6), "7plus": df.grid >= 7}.items():
    out[f"oof_mae_{name}"] = df.loc[mask, "resid"].abs().mean()
out["oof_mae_all"] = df["resid"].abs().mean()
out["rho_joy_nmsgs"] = spearmanr(df.emo_joy, df.n_msgs).statistic
out["ts_old_vs_finish_rho"] = spearmanr(df.team_strength_old, df.finish_position).statistic
out["ts_new_vs_finish_rho"] = spearmanr(df.team_strength, df.finish_position).statistic
pd.Series(out).to_csv("results/paper_numbers.csv", header=["value"])

# 5a. paired ΔMAE figure from compare_features output
fs = pd.read_csv("results/feature_sets.csv")
fs = fs[fs.features != "baseline"]
order = ["+keyword", "+SBERT mean", "+SBERT max", "+SBERT mean+max", "+SBERT late-weighted",
         "+SBERT concat", "+emotion mean", "+emotion max", "+emotion mean+max", "+keyword +SBERT",
         "+keyword +SBERT mean+max +emotion max"]
label = {"+keyword +SBERT mean+max +emotion max": "all three (CV-chosen)",
         "+SBERT late-weighted": "+SBERT late"}
plt.rcParams.update({"font.size": 7, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(3.25, 2.9), dpi=300)
y = np.arange(len(order))[::-1]
for k, (m, c, dy) in enumerate([("ridge", "#2a78d6", 0.17), ("gbm", "#eb6834", -0.17)]):
    s = fs[fs.model == m].set_index("features").loc[order]
    ax.errorbar(s.delta_vs_baseline, y + dy, xerr=s.delta_std, fmt="o", ms=2.6,
                color=c, elinewidth=0.8, capsize=1.5, label={"ridge": "Ridge", "gbm": "Gradient boosting"}[m])
ax.axvline(0, color="#444", lw=0.6)
ax.set_yticks(y, [label.get(o, o) for o in order])
ax.set_xlabel(r"$\Delta$ CV MAE vs. baseline (positions)")
ax.grid(axis="x", lw=0.3, alpha=0.5)
for s_ in ["top", "right"]:
    ax.spines[s_].set_visible(False)
for yy in (9.5, 4.5, 1.5):
    ax.axhline(yy, color="#bbb", lw=0.4, ls=":")
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.93))
fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
fig.savefig("report/fig_paired.pdf", bbox_inches="tight", pad_inches=0.02)

# 5b. joy quartile residuals by race window, race-bootstrap 95% CI
emo = pd.read_csv("data/emotion_scores.csv")
m2 = msgs.merge(emo, on="id")
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(3.25, 1.9), dpi=300)
summary = {}
for (name, cut), c in zip(rs.WINDOWS.items(), ["#9bb7d9", "#4f86c6", "#1d4f91"][::-1]):
    d = df[KEYS + ["resid", "race_key"]].merge(rs.window_features(m2, cut), on=KEYS)
    q = pd.qcut(d["joy"].rank(method="first"), 4, labels=False)
    by_race = dict(tuple(d.assign(q=q).groupby("race_key")))
    races = list(by_race)
    boots = []
    for _ in range(1000):
        b = pd.concat([by_race[r] for r in rng.choice(races, len(races))])
        boots.append(-b.groupby("q").resid.mean().reindex(range(4)).to_numpy())
    mean = -d.groupby(q).resid.mean().to_numpy()
    lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    x = np.arange(4) + {"first third": -0.22, "first half": 0, "whole race": 0.22}[name]
    ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], fmt="o-", ms=2.6, lw=0.9, color=c,
                elinewidth=0.7, capsize=1.5, label=f"{name} (n={len(d)})")
    summary[name] = {"quartiles": mean.round(3).tolist(), "gap": float(mean[3] - mean[0]),
                     "gap_lo": float(np.percentile([b[3] - b[0] for b in boots], 2.5)),
                     "gap_hi": float(np.percentile([b[3] - b[0] for b in boots], 97.5))}
ax.axhline(0, color="#444", lw=0.6)
ax.set_xticks(range(4), ["Q1\n(least joy)", "Q2", "Q3", "Q4\n(most joy)"])
ax.set_ylabel("Places gained vs.\nbaseline prediction")
ax.grid(axis="y", lw=0.3, alpha=0.5)
for s_ in ["top", "right"]:
    ax.spines[s_].set_visible(False)
ax.legend(frameon=False, fontsize=6, loc="upper left")
fig.tight_layout(pad=0.3)
fig.savefig("report/fig_joy.pdf", bbox_inches="tight", pad_inches=0.02)
json.dump(summary, open("results/joy_windows.json", "w"), indent=1)
print(pd.Series(out).round(4).to_string())
print(json.dumps(summary, indent=1))
print(imp.sort_values("importance", ascending=False).head(12).round(4).to_string(index=False))

# 6. significance and test-set uncertainty (results/paper_stats.csv)
# Nadeau-Bengio corrected resampled t-test on the paired CV deltas: var * (1/J + n_test/n_train)
from scipy.stats import t as tdist
import compare_features as cf
J, ratio = 25, 1 / 4
stats = []
for r in pd.read_csv("results/feature_sets.csv").itertuples():
    if r.features == "baseline":
        continue
    se = r.delta_std * np.sqrt(1 / J + ratio)
    stats.append({"model": r.model, "features": r.features, "delta": r.delta_vs_baseline,
                  "dstd": r.delta_std, "t": r.delta_vs_baseline / se,
                  "p": 2 * tdist.sf(abs(r.delta_vs_baseline / se), J - 1)})
for name in ("mean", "late", "max", "counts"):
    for m in ("ridge", "gbm"):
        d, s_ = out[f"agg_{name}_{m}_delta"], out[f"agg_{name}_{m}_dstd"]
        stats.append({"model": m, "features": f"keyword {name}", "delta": d, "dstd": s_,
                      "t": d / (s_ * np.sqrt(1 / J + ratio)),
                      "p": 2 * tdist.sf(abs(d / (s_ * np.sqrt(1 / J + ratio))), J - 1)})
stats = pd.DataFrame(stats)

# 2024-25: paired race-bootstrap interval for the change in test MAE (one fit per set)
d2, kw = tm.load("data/model_table.csv", [], False)
sb, em = {}, {}
for pool, path in cf.SBERT.items():
    d2, sb[pool] = cf.add_extra(d2, path, f"sbert-{pool}")
for pool, path in cf.EMOTION.items():
    d2, em[pool] = cf.add_extra(d2, path, f"emotion-{pool}")
B = tm.BASE
sets = {"+keyword": B + kw, **{f"+SBERT {p}": B + c for p, c in sb.items()},
        **{f"+emotion {p}": B + c for p, c in em.items()}, "+keyword +SBERT": B + kw + sb["mean"],
        "+keyword +SBERT mean+max +emotion max": B + kw + sb["mean+max"] + em["max"]}
tr2, te2 = d2.season <= 2023, d2.season >= 2024
y = d2.loc[te2, "finish_position"].to_numpy()
races = d2.loc[te2, "race_key"].to_numpy()
uniq = np.unique(races)
idx = {r: np.flatnonzero(races == r) for r in uniq}
rng = np.random.default_rng(0)
boot_races = [rng.choice(uniq, len(uniq)) for _ in range(2000)]
ci = []
for m in ("ridge", "gbm"):
    base_err = np.abs(y - tm.models(0)[m].fit(d2.loc[tr2, B], d2.loc[tr2, "finish_position"]).predict(d2.loc[te2, B]))
    for name, cols in sets.items():
        err = np.abs(y - tm.models(0)[m].fit(d2.loc[tr2, cols], d2.loc[tr2, "finish_position"]).predict(d2.loc[te2, cols]))
        diff = err - base_err
        bs = [diff[np.concatenate([idx[r] for r in b])].mean() for b in boot_races]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        ci.append({"model": m, "features": name, "test_delta": diff.mean(), "test_lo": lo, "test_hi": hi})
stats = stats.merge(pd.DataFrame(ci), on=["model", "features"], how="left")

# leakage ablation: paired spread of old minus new team strength
cvl = tm.grouped_cv(df, {"old": OLD, "new": tm.BASE})
pl = cvl.pivot_table(index=["seed", "fold", "model"], columns="features", values="mae")
for m, g in (pl["old"] - pl["new"]).groupby("model"):
    se = g.std() * np.sqrt(1 / J + ratio)
    stats.loc[len(stats)] = {"model": m, "features": "season-average team strength", "delta": g.mean(),
                             "dstd": g.std(), "t": g.mean() / se, "p": 2 * tdist.sf(abs(g.mean() / se), J - 1)}
stats.to_csv("results/paper_stats.csv", index=False)

# baseline OOF error by the coverage-figure grid buckets, and the sample flow
bins = pd.cut(df.grid, [0, 3, 6, 10, 15, 99], labels=["1-3", "4-6", "7-10", "11-15", "16+"])
print("oof MAE by grid:", df.resid.abs().groupby(bins, observed=True).mean().round(2).to_dict())
mt = pd.read_csv("data/model_table.csv")
print("driver-races", len(mt), "classified finishers", int((mt.dnf == 0).sum()),
      "with radio", int(((mt.dnf == 0) & (mt.has_radio == 1)).sum()))
print(stats.round(4).to_string(index=False))
