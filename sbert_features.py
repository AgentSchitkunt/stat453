"""Sentence-BERT features: encode each message, pool per driver-race, reduce with PCA.

Pooling (--pool):
  mean     average of message embeddings (default, writes data/sbert_feats.csv)
  max      element-wise max over messages
  meanmax  mean and max side by side
  late     weighted mean, weight exp(3 * (frac - 1)) with frac = share of the race elapsed
  concat   all of a driver's messages joined in time order and encoded as one text

Per-message embeddings are cached in data/sbert_embeddings.npy / data/sbert_ids.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

KEYS = ["season", "round", "driver_number"]
POOLS = ["mean", "max", "meanmax", "late", "concat"]


def device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def encode(texts, model_name, batch_size):
    from sentence_transformers import SentenceTransformer
    dev = device()
    print(f"encoding {len(texts)} texts on {dev}")
    model = SentenceTransformer(model_name, device=dev)
    return model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                        convert_to_numpy=True, normalize_embeddings=True)


def race_fraction(msgs):
    """Share of the race elapsed when each message was sent, clipped to [0, 1]."""
    if "race_start" not in msgs:
        raise SystemExit("--pool late needs race_start/race_end; rerun prep_radio.py")
    ts, start, end = (pd.to_datetime(msgs[c], utc=True, format="ISO8601")
                      for c in ("ts", "race_start", "race_end"))
    return ((ts - start) / (end - start)).clip(0, 1).to_numpy()


def pool(emb, keys, how, frac=None):
    """Pool per-message embeddings (rows aligned with `keys`) to one row per driver-race."""
    E = pd.DataFrame(emb, index=pd.MultiIndex.from_frame(keys[KEYS]))
    g = E.groupby(level=KEYS)
    if how == "mean":
        return g.mean()
    if how == "max":
        return g.max()
    if how == "meanmax":
        return g.mean().join(g.max(), lsuffix="_mean", rsuffix="_max")
    if how == "late":
        w = pd.Series(np.exp(3 * (frac - 1)), index=E.index)
        return E.mul(w, axis=0).groupby(level=KEYS).sum().div(
            w.groupby(level=KEYS).sum(), axis=0)
    raise ValueError(how)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--messages", default="data/radio_messages_clean.csv")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--pool", default="mean", choices=POOLS)
    ap.add_argument("--pca", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--outdir", default="data")
    ap.add_argument("--out", default=None,
                    help="output CSV (default: data/sbert_feats.csv for mean, "
                         "data/sbert_<pool>_feats.csv otherwise)")
    args = ap.parse_args()
    out = Path(args.outdir)
    out_csv = Path(args.out) if args.out else out / (
        "sbert_feats.csv" if args.pool == "mean" else f"sbert_{args.pool}_feats.csv")

    msgs = pd.read_csv(args.messages)
    texts = msgs["transcription"].fillna("").astype(str)

    if args.pool == "concat":
        # shortcut: MiniLM truncates at 256 tokens, so very chatty driver-races lose their end
        order = msgs.assign(_t=texts).sort_values(KEYS + ["ts"])
        joined = order.groupby(KEYS)["_t"].agg(" ".join)
        pooled = pd.DataFrame(encode(joined.tolist(), args.model, args.batch_size),
                              index=joined.index)
    else:
        emb_path, ids_path = out / "sbert_embeddings.npy", out / "sbert_ids.csv"
        if emb_path.exists() and ids_path.exists() and \
                pd.read_csv(ids_path)["id"].tolist() == msgs["id"].tolist():
            emb = np.load(emb_path)
            print(f"cached embeddings {emb.shape}")
        else:
            emb = encode(texts.tolist(), args.model, args.batch_size)
            np.save(emb_path, emb)
            msgs[["id"] + KEYS].to_csv(ids_path, index=False)
        frac = race_fraction(msgs) if args.pool == "late" else None
        pooled = pool(emb, msgs, args.pool, frac)

    pca = PCA(n_components=args.pca, random_state=0)
    Z = pca.fit_transform(pooled.values)
    print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.1%}")

    prefix = "sbert" if args.pool == "mean" else f"sbert_{args.pool}"
    feats = pd.DataFrame(Z, columns=[f"{prefix}_pc{i}" for i in range(args.pca)],
                         index=pooled.index).reset_index()
    feats[KEYS] = feats[KEYS].astype(int)
    feats.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} {feats.shape}")


if __name__ == "__main__":
    main()
