# F1 team radio and race performance

STAT 453 project. Do team radio features predict finishing position beyond
grid, qualifying and team strength?

## Layout

```
data/      race table, cleaned radio messages, model table, SBERT and emotion features
results/   CV and temporal results, feature importance, feature-set comparison, figures
tests/     pipeline self-checks
*.py       pipeline scripts (run from the repo root)
```

## Setup

```
pip install -r requirements.txt
```

Versions are pinned to the environment the committed results were produced in (Python 3.10, macOS);
older pins such as numpy 1.26 may not install on Python 3.13.

## Pipeline

```
bash run_all.sh
```

- `build_race_table.py`: driver x race table from F1DB (pinned commit), 2018-2025 -> `data/race_table.csv`
- `prep_radio.py`: MikCil radio metadata, joined to races, post-race messages removed -> `data/radio_messages_clean.csv`, `data/model_table.csv`
- `sbert_features.py`: Sentence-BERT embeddings pooled per driver-race, then PCA -> `data/sbert_feats.csv` (`--pool max|meanmax|late|concat` -> `data/sbert_<pool>_feats.csv`)
- `emotion_features.py`: per-message emotion probabilities (j-hartmann DistilRoBERTa, 7 emotions) -> `data/emotion_scores.csv`
- `aggregate_extra.py`: per-message features (keyed by `id`) -> driver-race features (`--agg mean max std`)
- `train_models.py`: Ridge / GBM, baseline vs baseline + radio -> `results/` (`--extra` adds feature files)
- `compare_features.py`: every feature set and pooling method on the same CV folds and temporal split -> `results/feature_sets.csv`, `fig_feature_sets.png`, `fig_pooling.png`, `fig_coverage.png`
- `radio_signal.py`: does radio say anything beyond grid and team? Out-of-fold baseline residuals vs radio features from the whole race, first half and first third (Bonferroni), first-half joy quartiles with a race-bootstrap CI -> `results/radio_signal_correlations.csv`, `results/radio_signal_summary.csv`
- `tests/check_pipeline.py`: assert-based checks (also run at the end of `run_all.sh`)

## Notes

- Messages are matched to races by season + GP name and to drivers by car number.
- Messages after race start + winner's race time are dropped (post-race radio gives away the result).
- Start times: F1DB for 2024-25, jolpica API for 2018-23 (cached in `data/race_starts.json`).
- Target is finishing position for classified finishers only.
- `team_strength` is the constructor's mean grid over all its starters in this and earlier rounds of the season (grid is set before the race, so no outcome or later race is used).
- Pooling for SBERT/emotion is chosen on grouped CV only; the 2024-25 temporal test is reported, never used to choose.
- MikCil radio is broadcast-selected, so front-runners have much better coverage.
- No 2022 radio in MikCil; 2025 is partial.
