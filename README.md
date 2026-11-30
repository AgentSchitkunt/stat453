# F1 team radio and race performance

STAT 453 project. Do team radio features predict finishing position beyond
grid, qualifying and team strength?

## Layout

```
data/      race table, cleaned radio messages, model table, SBERT features
results/   CV and temporal results, feature importance, figures
*.py       pipeline scripts (run from the repo root)
```

## Setup

```
pip install pandas pyarrow pyyaml scikit-learn scipy matplotlib huggingface_hub fsspec sentence-transformers
```

## Pipeline

```
bash run_all.sh
```

- `build_race_table.py`: driver x race table from F1DB, 2018-2025 -> `data/race_table.csv`
- `prep_radio.py`: MikCil radio metadata, joined to races, post-race messages removed -> `data/radio_messages_clean.csv`, `data/model_table.csv`
- `train_models.py`: Ridge / GBM, baseline vs baseline + radio -> `results/`
- `sbert_features.py`: Sentence-BERT embeddings -> `data/sbert_feats.csv`
- `aggregate_extra.py`: per-message features (keyed by `id`) -> driver-race features for `--extra`

Adding features:

```
python aggregate_extra.py --per-message data/emotion_scores.csv --out data/emotion_feats.csv
python train_models.py --extra data/emotion_feats.csv data/sbert_feats.csv --outdir results/extra
```

## Notes

- Messages are matched to races by season + GP name and to drivers by car number.
- Messages after race start + winner's race time are dropped (post-race radio gives away the result).
- Start times: F1DB for 2024-25, jolpica API for 2018-23 (cached in `data/race_starts.json`).
- Target is finishing position for classified finishers only.
- MikCil radio is broadcast-selected, so front-runners have much better coverage.
- No 2022 radio in MikCil; 2025 is partial.
