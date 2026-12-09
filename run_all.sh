#!/usr/bin/env bash
set -euo pipefail

# F1DB commit the committed data/race_table.csv was built from
F1DB_COMMIT=4e06358bab6493eec219e9479283cced5f40c8e3

mkdir -p data results
if [ ! -d f1db ]; then
  git init -q f1db
  git -C f1db fetch -q --depth 1 https://github.com/f1db/f1db "$F1DB_COMMIT"
  GIT_LFS_SKIP_SMUDGE=1 git -C f1db checkout -q FETCH_HEAD
fi
python build_race_table.py --f1db f1db/src/data
python prep_radio.py

# text features (embeddings and emotion scores are cached in data/)
python sbert_features.py
for pool in max meanmax late concat; do
  python sbert_features.py --pool "$pool"
done
python emotion_features.py
python aggregate_extra.py --per-message data/emotion_scores.csv --prefix emo --out data/emotion_feats.csv
python aggregate_extra.py --per-message data/emotion_scores.csv --prefix emo --agg max --out data/emotion_max_feats.csv
python aggregate_extra.py --per-message data/emotion_scores.csv --prefix emo --agg mean max --out data/emotion_meanmax_feats.csv

# models
python train_models.py
python train_models.py --extra data/sbert_feats.csv --outdir results/sbert
python compare_features.py
python radio_signal.py
python paper_numbers.py   # report tables and figures (report/fig_paired.pdf, report/fig_joy.pdf)
python attention_mil.py   # learned attention pooling (whole race)
python attention_mil.py --window 0.5
python attention_mil.py --window 0.3333
python attention_mil.py --window 0.9

python tests/check_pipeline.py
