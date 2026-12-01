"""Self-checks for the pipeline. Run from the repo root: python tests/check_pipeline.py

Writes only to a temporary directory.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import build_race_table  # noqa: E402
import prep_radio  # noqa: E402
import sbert_features  # noqa: E402
import train_models  # noqa: E402

KEYS = ["season", "round", "driver_number"]
TMP = Path(tempfile.mkdtemp())


def check(name, cond):
    assert cond, name
    print(f"ok  {name}")


# race table helpers
check("parse_duration h:mm:ss", abs(build_race_table.parse_duration("1:29:33.283") - 5373.283) < 1e-9)
check("parse_duration m:ss", build_race_table.parse_duration("1:05.5") == 65.5)

# keyword features
f = prep_radio.message_features(pd.Series(["Box box, plan B. Copy?"])).iloc[0]
check("message_features instructions", f.n_instructions == 3)
check("message_features words/sentences", f.n_words == 5 and f.n_sentences == 2)
check("message_features question/ack", f.is_question == 1 and f.has_ack == 1 and f.n_numbers == 0)

# team_strength: cumulative mean of grid over this and earlier rounds, all starters
toy = pd.DataFrame({"season": 2020, "constructor_id": "a", "round": [1, 1, 2, 2, 3, 3],
                    "grid": [1, 3, 5, 7, 2, 2]})
ts = train_models.team_strength(toy).tolist()
check("team_strength values", np.allclose(ts, [2, 2, 4, 4, 20 / 6, 20 / 6]))
later = toy.assign(grid=[1, 3, 5, 7, 20, 20])
check("team_strength ignores later rounds",
      train_models.team_strength(later).tolist()[:4] == ts[:4])
other = pd.concat([toy, toy.assign(constructor_id="b", grid=10)])
check("team_strength per team", train_models.team_strength(other).tolist()[:6] == ts)

# SBERT pooling
keys = pd.DataFrame({"season": 2020, "round": 1, "driver_number": [1, 1, 2]})
emb = np.array([[1.0, 0.0], [3.0, 2.0], [5.0, 5.0]])
check("pool mean", np.allclose(sbert_features.pool(emb, keys, "mean").values, [[2, 1], [5, 5]]))
check("pool max", np.allclose(sbert_features.pool(emb, keys, "max").values, [[3, 2], [5, 5]]))
check("pool meanmax shape", sbert_features.pool(emb, keys, "meanmax").shape == (2, 4))
late = sbert_features.pool(emb, keys, "late", frac=np.array([0.0, 1.0, 0.5])).values
w = np.exp(-3)
check("pool late", np.allclose(late, [[(w * 1 + 3) / (1 + w), 2 / (1 + w)], [5, 5]]))

# aggregate_extra pooling (a script, so run it)
pd.DataFrame({"id": ["m1", "m2", "m3", "x"], "season": 2020, "round": 1,
              "driver_number": [1, 1, 2, 3]}).to_csv(TMP / "msgs.csv", index=False)
pd.DataFrame({"id": ["m1", "m2", "m3"], "a": [1.0, 3.0, 5.0]}).to_csv(TMP / "f.csv", index=False)


def aggregate(*extra):
    subprocess.run([sys.executable, str(ROOT / "aggregate_extra.py"), "--per-message",
                    str(TMP / "f.csv"), "--messages", str(TMP / "msgs.csv"),
                    "--out", str(TMP / "o.csv"), "--prefix", "p", *extra],
                   check=True, capture_output=True)
    return pd.read_csv(TMP / "o.csv")


o = aggregate()
check("aggregate default mean, names unchanged", list(o.columns) == KEYS + ["p_a"]
      and o.p_a.tolist() == [2.0, 5.0])
o = aggregate("--agg", "mean", "max")
check("aggregate mean+max", list(o.columns) == KEYS + ["p_a_mean", "p_a_max"]
      and o.p_a_max.tolist() == [3.0, 5.0])

# prep_radio reproduces the committed data
shutil.copy(ROOT / "data/race_starts.json", TMP / "starts.json")
subprocess.run([sys.executable, str(ROOT / "prep_radio.py"), "--outdir", str(TMP),
                "--race-table", str(ROOT / "data/race_table.csv"),
                "--meta", str(ROOT / "data/radio_meta.parquet"),
                "--starts-cache", str(TMP / "starts.json")],
               check=True, capture_output=True)
for name in ["radio_messages_clean.csv", "model_table.csv"]:
    check(f"prep_radio reproduces {name}",
          pd.read_csv(TMP / name).equals(pd.read_csv(ROOT / "data" / name)))

# generated per-message files line up with the kept messages
msgs = pd.read_csv(ROOT / "data/radio_messages_clean.csv")
emo_path = ROOT / "data/emotion_scores.csv"
if emo_path.exists():
    emo = pd.read_csv(emo_path)
    check("emotion ids match messages", emo["id"].tolist() == msgs["id"].tolist())
    check("emotion probabilities sum to 1", np.allclose(emo.drop(columns="id").sum(1), 1, atol=1e-3))
check("sbert ids match messages",
      pd.read_csv(ROOT / "data/sbert_ids.csv")["id"].tolist() == msgs["id"].tolist())

shutil.rmtree(TMP)
print("\nall checks passed")
