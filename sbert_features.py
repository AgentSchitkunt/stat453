"""Sentence-BERT features: encode each message, average per driver-race, reduce with PCA.

Writes data/sbert_feats.csv (sbert_pc0..N) and caches per-message embeddings in
data/sbert_embeddings.npy / data/sbert_ids.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

KEYS = ["season", "round", "driver_number"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--messages", default="data/radio_messages_clean.csv")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--pca", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--outdir", default="data")
    args = ap.parse_args()
    out = Path(args.outdir)

    msgs = pd.read_csv(args.messages)
    texts = msgs["transcription"].fillna("").astype(str).tolist()
    emb_path, ids_path = out / "sbert_embeddings.npy", out / "sbert_ids.csv"

    if emb_path.exists() and ids_path.exists() and \
            pd.read_csv(ids_path)["id"].tolist() == msgs["id"].tolist():
        emb = np.load(emb_path)
        print(f"cached embeddings {emb.shape}")
    else:
        from sentence_transformers import SentenceTransformer
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"encoding {len(texts)} messages on {device}")
        model = SentenceTransformer(args.model, device=device)
        emb = model.encode(texts, batch_size=args.batch_size, show_progress_bar=True,
                           convert_to_numpy=True, normalize_embeddings=True)
        np.save(emb_path, emb)
        msgs[["id"] + KEYS].to_csv(ids_path, index=False)

    df = pd.DataFrame(emb, columns=[f"e{i}" for i in range(emb.shape[1])])
    df[KEYS] = msgs[KEYS].values
    mean_emb = df.groupby(KEYS).mean()

    pca = PCA(n_components=args.pca, random_state=0)
    Z = pca.fit_transform(mean_emb.values)
    print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.1%}")

    feats = pd.DataFrame(Z, columns=[f"sbert_pc{i}" for i in range(args.pca)],
                         index=mean_emb.index).reset_index()
    feats[KEYS] = feats[KEYS].astype(int)
    feats.to_csv(out / "sbert_feats.csv", index=False)
    print(f"wrote {out / 'sbert_feats.csv'} {feats.shape}")


if __name__ == "__main__":
    main()
