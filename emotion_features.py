"""Per-message emotion scores from j-hartmann/emotion-english-distilroberta-base.

Writes data/emotion_scores.csv: id + one probability per emotion (anger, disgust, fear,
joy, neutral, sadness, surprise). Pool to driver-race level with aggregate_extra.py.
"""
import argparse
from pathlib import Path

import pandas as pd

MODEL = "j-hartmann/emotion-english-distilroberta-base"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--messages", default="data/radio_messages_clean.csv")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="data/emotion_scores.csv")
    args = ap.parse_args()
    out = Path(args.out)

    msgs = pd.read_csv(args.messages)
    if out.exists() and pd.read_csv(out, usecols=["id"])["id"].tolist() == msgs["id"].tolist():
        print(f"cached {out}")
        return

    import torch
    from transformers import pipeline
    dev = "cuda" if torch.cuda.is_available() else \
        "mps" if torch.backends.mps.is_available() else "cpu"
    clf = pipeline("text-classification", model=args.model, top_k=None, device=dev,
                   truncation=True)
    texts = msgs["transcription"].fillna("").astype(str).tolist()
    print(f"scoring {len(texts)} messages on {dev}")
    preds = clf(texts, batch_size=args.batch_size)
    scores = pd.DataFrame([{p["label"]: p["score"] for p in pr} for pr in preds])
    scores = scores[sorted(scores.columns)]
    scores.loc[[not t.strip() for t in texts]] = 0.0  # no text, no emotion
    scores.insert(0, "id", msgs["id"])
    scores.to_csv(out, index=False)
    print(f"wrote {out} {scores.shape}")


if __name__ == "__main__":
    main()
