"""Emotion and aggregation experiments under the paper's setup (origin/main train_models.py).

    mkdir -p /tmp/pe && git show origin/main:train_models.py > /tmp/pe/tm_main.py
    python report/paper_setup_experiments.py /tmp/pe   # writes /tmp/pe/paper_exp.csv
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from tm_main import load, grouped_cv, models, BASE, RADIO, KEYS
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

df, radio = load("data/model_table.csv", ["data/sbert_feats.csv", "data/emotion_feats.csv"], False)
SB = [c for c in df.columns if c.startswith("sbert_pc")]
EMO = [c for c in df.columns if c.startswith("emo_")]

# keyword aggregation variants from per-message features
m = pd.read_csv("data/radio_messages_clean.csv")
for c in ["ts", "race_start", "race_end"]: m[c] = pd.to_datetime(m[c], utc=True, format="mixed")
m["t_frac"] = (m.ts - m.race_start) / (m.race_end - m.race_start)
AGG = {"n_msgs": ("id", "count"), "mean_words": ("n_words", "mean"), "max_words": ("n_words", "max"),
       "mean_info_units": ("info_units", "mean"), "share_complex": ("is_complex", "mean"),
       "share_questions": ("is_question", "mean"), "share_ack": ("has_ack", "mean"),
       "share_frustration": ("has_frustration", "mean"), "mean_numbers": ("n_numbers", "mean")}
# sanity: recomputed mean features match the table
chk = m.groupby(KEYS).agg(**AGG).reset_index().merge(df[KEYS + RADIO], on=KEYS, suffixes=("", "_t"))
assert len(chk) == len(df) and all(np.allclose(chk[c], chk[c + "_t"]) for c in RADIO)
late = m[m.t_frac >= 2 / 3].groupby(KEYS).agg(**AGG).add_prefix("late_").reset_index()
MAXA = {"n_msgs": ("id", "count"), "max_words": ("n_words", "max"), "max_info_units": ("info_units", "max"),
        "max_numbers": ("n_numbers", "max"), "any_complex": ("is_complex", "max"),
        "any_question": ("is_question", "max"), "any_ack": ("has_ack", "max"),
        "any_frustration": ("has_frustration", "max")}
mx = m.groupby(KEYS).agg(**MAXA).add_prefix("mx_").reset_index()
CNT = dict(AGG); CNT.update({"share_complex": ("is_complex", "sum"), "share_questions": ("is_question", "sum"),
                             "share_ack": ("has_ack", "sum"), "share_frustration": ("has_frustration", "sum")})
cnt = m.groupby(KEYS).agg(**CNT).add_prefix("cnt_").reset_index()
for t in (late, mx, cnt):
    df = df.merge(t, on=KEYS, how="left")
LATE = [c for c in df if c.startswith("late_")]; MX = [c for c in df if c.startswith("mx_")]
CN = [c for c in df if c.startswith("cnt_")]
df[LATE] = df[LATE].fillna(0)
print("driver-races", len(df), "with no last-third message", int((df.late_n_msgs == 0).sum()),
      f"({(df.late_n_msgs == 0).mean():.1%}); messages in last third {int((m.t_frac >= 2/3).sum())} of {len(m)}")
print("t_frac range", round(m.t_frac.min(), 3), round(m.t_frac.max(), 3))

feats = {"baseline": BASE, "+keyword": BASE + RADIO, "+SBERT": BASE + SB, "+keyword+SBERT": BASE + RADIO + SB,
         "+emotion": BASE + EMO, "+keyword+SBERT+emotion": BASE + RADIO + SB + EMO,
         "agg_late": BASE + LATE, "agg_max": BASE + MX, "agg_counts": BASE + CN}
cv = grouped_cv(df, feats)
summ = cv.groupby(["model", "features"]).mae.agg(["mean", "std"]).round(3)
piv = cv.pivot_table(index=["seed", "fold", "model"], columns="features", values="mae")
rows = []
for f in feats:
    d = piv[f] - piv["baseline"]
    for mod, g in d.groupby("model"):
        rows.append({"model": mod, "features": f, "cv_mean": summ.loc[(mod, f), "mean"], "cv_std": summ.loc[(mod, f), "std"],
                     "delta": round(g.mean(), 3), "delta_std": round(g.std(), 3), "share_better": round((g < 0).mean(), 2)})
tr, te = df.season <= 2023, df.season >= 2024
for r in rows:
    mdl = models(0)[r["model"]].fit(df.loc[tr, feats[r["features"]]], df.loc[tr, "finish_position"])
    p = mdl.predict(df.loc[te, feats[r["features"]]])
    r["temporal_mae"] = round(mean_absolute_error(df.loc[te, "finish_position"], p), 3)
    r["temporal_rho"] = round(spearmanr(df.loc[te, "finish_position"], p).statistic, 3)
out = pd.DataFrame(rows).sort_values(["model", "features"])
print(out.to_string(index=False))
out.to_csv(sys.argv[1] + "/paper_exp.csv", index=False)

# residual correlations (paper's Table resid procedure: Ridge baseline OOF, averaged over 5 seeds)
res = np.zeros(len(df))
for seed in range(5):
    races = df.race_key.unique(); rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(races), np.arange(len(races)) % 5)); fold = df.race_key.map(fold_of)
    for f in range(5):
        trm, tem = fold != f, fold == f
        mdl = models(seed)["ridge"].fit(df.loc[trm, BASE], df.loc[trm, "finish_position"])
        res[tem.values] += (df.loc[tem, "finish_position"] - mdl.predict(df.loc[tem, BASE])).values / 5
for c in ["n_msgs", "mean_numbers", "share_questions"] + EMO:
    r = spearmanr(df[c], res); print(f"resid rho {c:18s} {r.statistic:+.3f} p={r.pvalue:.3g}")

# emotion permutation importance with GBM all features (paper Table imp setup) and emotion-only
from sklearn.inspection import permutation_importance
for name, cols in [("all", BASE + RADIO + SB + EMO), ("emotion", BASE + EMO)]:
    g = models(0)["gbm"].fit(df.loc[tr, cols], df.loc[tr, "finish_position"])
    pi = permutation_importance(g, df.loc[te, cols], df.loc[te, "finish_position"], scoring="neg_mean_absolute_error", n_repeats=20, random_state=0)
    imp = pd.Series(pi.importances_mean, cols).sort_values(ascending=False)
    print(name, imp.round(4).head(8).to_dict(), "emo:", imp[EMO].round(4).to_dict())
print("emotion means across driver-races:", df[EMO].mean().round(3).to_dict())
