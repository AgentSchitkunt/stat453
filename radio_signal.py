"""Does radio say anything about the finish beyond grid and team? (numbers on the results slides)

1. Out-of-fold Ridge predictions from the baseline features (same race-grouped folds and seeds as
   train_models.py). Residual = finish - prediction, so negative = finished better than expected.
2. Spearman correlation of each radio feature with that residual, using radio from the whole race,
   the first half or the first third (race fraction from race_start/race_end), Bonferroni per window.
3. First-half joy quartiles: mean places gained beyond prediction, with a race-clustered bootstrap
   CI for the top-minus-bottom quartile gap.
4. How much of the raw message-count link to finishing position the baseline explains, and how
   often messages are "complex" (5+ information units, Cardosi 1993).

Writes results/radio_signal_correlations.csv and results/radio_signal_summary.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import train_models as tm

KEYS = tm.KEYS
MSG_FEATS = {"n_msgs": ("id", "count"), "mean_numbers": ("n_numbers", "mean"),
             "mean_info_units": ("info_units", "mean"), "share_complex": ("is_complex", "mean"),
             "mean_words": ("n_words", "mean"), "share_frustration": ("has_frustration", "mean"),
             "share_questions": ("is_question", "mean"), "share_ack": ("has_ack", "mean")}
EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
WINDOWS = {"whole race": 1.0, "first half": 0.5, "first third": 1 / 3}


def oof_residuals(df, seeds=5, k=5):
    """Baseline Ridge predictions averaged over seeds, each from a model that never saw that race."""
    races = df["race_key"].unique()
    pred = np.zeros((seeds, len(df)))
    for seed in range(seeds):
        fold_of = dict(zip(np.random.default_rng(seed).permutation(races), np.arange(len(races)) % k))
        fold = df["race_key"].map(fold_of)
        for f in range(k):
            tr, te = fold != f, fold == f
            m = tm.models(seed)["ridge"].fit(df.loc[tr, tm.BASE], df.loc[tr, "finish_position"])
            pred[seed, te.to_numpy()] = m.predict(df.loc[te, tm.BASE])
    return df["finish_position"] - pred.mean(0)


def window_features(msgs, cut):
    w = msgs[(msgs["frac"] >= 0) & (msgs["frac"] <= cut)]
    agg = {**MSG_FEATS, **{e: (e, "mean") for e in EMOTIONS}}
    return w.groupby(KEYS).agg(**agg).reset_index()


def quartile_gap(d, col):
    q = pd.qcut(d[col].rank(method="first"), 4, labels=False)
    return d["resid"][q == 3].mean() - d["resid"][q == 0].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="data/model_table.csv")
    ap.add_argument("--messages", default="data/radio_messages_clean.csv")
    ap.add_argument("--emotions", default="data/emotion_scores.csv")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out = Path(args.outdir)

    df, _ = tm.load(args.table, [], False)
    df["resid"] = oof_residuals(df)

    msgs = pd.read_csv(args.messages).merge(pd.read_csv(args.emotions), on="id")
    t = {c: pd.to_datetime(msgs[c], utc=True, format="ISO8601") for c in ("ts", "race_start", "race_end")}
    msgs["frac"] = (t["ts"] - t["race_start"]) / (t["race_end"] - t["race_start"])

    rows = []
    for name, cut in WINDOWS.items():
        d = df[KEYS + ["resid", "race_key"]].merge(window_features(msgs, cut), on=KEYS)
        feats = [c for c in d.columns if c not in KEYS + ["resid", "race_key"]]
        for c in feats:
            r = spearmanr(d[c], d["resid"])
            rows.append({"window": name, "feature": c, "n": len(d), "rho": r.statistic,
                         "p": r.pvalue, "bonferroni_sig": r.pvalue < 0.05 / len(feats)})
        if name == "first half":
            half = d
    corr = pd.DataFrame(rows).sort_values(["window", "p"])
    corr.to_csv(out / "radio_signal_correlations.csv", index=False)

    gap = quartile_gap(half, "joy")
    rng = np.random.default_rng(0)
    by_race = dict(tuple(half.groupby("race_key")))
    races = list(by_race)
    boot = [quartile_gap(pd.concat([by_race[r] for r in rng.choice(races, len(races))]), "joy")
            for _ in range(args.n_boot)]
    q = pd.qcut(half["joy"].rank(method="first"), 4, labels=False)
    raw = spearmanr(df["n_msgs"], df["finish_position"]).statistic
    adj = spearmanr(df["n_msgs"], df["resid"]).statistic
    summary = pd.DataFrame([
        ("first-half driver-races", len(half)),
        *[(f"joy quartile {i + 1} places gained beyond prediction", -half["resid"][q == i].mean())
          for i in range(4)],
        ("joy top-minus-bottom places gained", -gap),
        ("joy gap 95% race-bootstrap low", -np.percentile(boot, 97.5)),
        ("joy gap 95% race-bootstrap high", -np.percentile(boot, 2.5)),
        ("n_msgs vs finish spearman (raw)", raw),
        ("n_msgs vs residual spearman", adj),
        ("share of raw rho^2 explained by baseline", 1 - (adj / raw) ** 2),
        ("share of messages with 5+ information units", msgs["is_complex"].mean()),
    ], columns=["quantity", "value"])
    summary.to_csv(out / "radio_signal_summary.csv", index=False)

    with pd.option_context("display.width", 160):
        print(corr[corr["bonferroni_sig"]].round(4).to_string(index=False))
        print()
        print(summary.round(3).to_string(index=False))
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
