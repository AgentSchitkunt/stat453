#!/usr/bin/env bash
set -euo pipefail

mkdir -p data results
[ -d f1db ] || GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/f1db/f1db
python build_race_table.py --f1db f1db/src/data
python prep_radio.py
python train_models.py
