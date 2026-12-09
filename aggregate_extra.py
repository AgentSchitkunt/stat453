"""Average per-message features (CSV with an `id` column) to driver-race level.

Only messages in data/radio_messages_clean.csv are used. Output is keyed by
season, round, driver_number for train_models.py --extra.
"""
import argparse

import pandas as pd

KEYS = ["season", "round", "driver_number"]

ap = argparse.ArgumentParser()
ap.add_argument("--per-message", required=True)
ap.add_argument("--messages", default="data/radio_messages_clean.csv")
ap.add_argument("--out", required=True)
ap.add_argument("--prefix", default=None, help="column prefix, defaults to file name")
ap.add_argument("--pca", type=int, default=0,
                help="PCA components (0 = no PCA)")
ap.add_argument("--agg", nargs="+", default=["mean"], choices=["mean", "max", "std"],
                help="how to pool messages per driver-race (several allowed)")
args = ap.parse_args()

feats = pd.read_csv(args.per_message)
msgs = pd.read_csv(args.messages, usecols=["id"] + KEYS)
cols = [c for c in feats.select_dtypes("number").columns if c not in KEYS]

if args.pca:
    from sklearn.decomposition import PCA
    X = PCA(n_components=args.pca, random_state=0).fit_transform(feats[cols].fillna(0))
    feats = pd.concat([feats[["id"]],
                       pd.DataFrame(X, columns=[f"pc{i}" for i in range(args.pca)])], axis=1)
    cols = [f"pc{i}" for i in range(args.pca)]

df = msgs.merge(feats[["id"] + cols], on="id", how="inner")
print(f"matched {len(df)}/{len(msgs)} kept messages")
prefix = args.prefix or args.per_message.rsplit("/", 1)[-1].rsplit(".", 1)[0]
agg = df.groupby(KEYS)[cols].agg(args.agg)
# mean alone keeps the original column names
agg.columns = [f"{prefix}_{c}" if args.agg == ["mean"] else f"{prefix}_{c}_{a}"
               for c, a in agg.columns]
agg = agg.reset_index()
agg.to_csv(args.out, index=False)
print(f"wrote {args.out}: {len(agg)} driver-races x {agg.shape[1] - len(KEYS)} features")
