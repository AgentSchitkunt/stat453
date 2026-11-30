#!/usr/bin/env bash
set -euo pipefail

[ -d f1db ] || GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/f1db/f1db
python build_race_table.py --f1db f1db/src/data --out race_table.csv
python prep_radio.py --race-table race_table.csv
mkdir -p results
python train_models.py --table model_table.csv --outdir results
