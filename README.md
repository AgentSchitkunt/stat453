# F1 team radio and race performance

STAT 453 project. Do team radio features predict finishing position beyond
grid, qualifying and team strength?

## Setup

```
pip install pandas pyarrow pyyaml scikit-learn scipy matplotlib huggingface_hub fsspec
```

## Pipeline

```
bash run_all.sh
```

- `build_race_table.py`: driver x race table from F1DB, 2018-2025 -> `race_table.csv`
- `prep_radio.py`: MikCil radio metadata, joined to races, post-race messages removed -> `radio_messages_clean.csv`, `model_table.csv`
- `train_models.py`: Ridge / GBM, baseline vs baseline + radio -> `results/`
- `aggregate_extra.py`: per-message features (keyed by `id`) -> driver-race features for `--extra`
- `sbert_features.py`: Sentence-BERT embeddings -> `sbert_feats.csv`

Adding new features:

```
python aggregate_extra.py --per-message emotion_scores.csv --out emotion_feats.csv
python train_models.py --table model_table.csv --extra emotion_feats.csv sbert_feats.csv --outdir results
```

## Notes

- Messages are matched to races by season + GP name and to drivers by car number.
- Messages after race start + winner's race time are dropped (post-race radio gives away the result).
- Start times: F1DB for 2024-25, jolpica API for 2018-23 (cached in `race_starts.json`).
- Target is finishing position for classified finishers only.
- MikCil radio is broadcast-selected, so front-runners have much better coverage.
- No 2022 radio in MikCil; 2025 is partial.
