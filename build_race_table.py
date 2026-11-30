"""Build a driver x race table (2018-2025) from F1DB (github.com/f1db/f1db)."""
import argparse
from pathlib import Path

import pandas as pd
import yaml

SEASONS = range(2018, 2026)


def load_yaml(path):
    if not path.exists():
        return []
    with open(path) as f:
        return yaml.safe_load(f) or []


def to_int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def parse_duration(t: str):
    """'1:29:33.283' -> seconds"""
    parts = [float(p) for p in t.split(":")]
    secs = 0.0
    for p in parts:
        secs = secs * 60 + p
    return secs


def build(f1db_data: Path) -> pd.DataFrame:
    gp_names = {}
    for f in (f1db_data / "grands-prix").glob("*.yml"):
        d = load_yaml(f)
        gp_names[d["id"]] = d.get("fullName")
    rows = []
    for season in SEASONS:
        races_dir = f1db_data / "seasons" / str(season) / "races"
        for race_dir in sorted(races_dir.iterdir()):
            race = load_yaml(race_dir / "race.yml")
            results = load_yaml(race_dir / "race-results.yml")
            quali = load_yaml(race_dir / "qualifying-results.yml")
            if not results:
                continue

            quali_pos = {q["driverId"]: to_int(q.get("position")) for q in quali}

            # start time only available for 2024+, rest filled in prep_radio.py
            t = race.get("time")
            if isinstance(t, int):  # yaml parses "16:00" as sexagesimal
                t = f"{t // 60:02d}:{t % 60:02d}"
            start_utc = f"{race['date']}T{t}:00Z" if t else None
            winner_s = None
            for r in results:
                if str(r.get("position")) == "1" and r.get("time"):
                    winner_s = parse_duration(str(r["time"]))

            # pit lane starters go to the back of the grid
            numeric_grids = [to_int(r.get("gridPosition")) for r in results]
            back_of_grid = max(g for g in numeric_grids if g) + 1

            for r in results:
                grid_raw = r.get("gridPosition")
                if grid_raw is None or grid_raw == "":
                    continue  # DNS
                pit_lane = str(grid_raw) == "PL"
                grid = back_of_grid if pit_lane else to_int(grid_raw)

                pos_raw = r.get("position")
                finish = to_int(pos_raw)
                rows.append({
                    "season": season,
                    "round": race["round"],
                    "race_date": str(race["date"]),
                    "race_start_utc": start_utc,
                    "winner_race_seconds": winner_s,
                    "grand_prix_id": race["grandPrixId"],
                    "grand_prix_name": gp_names.get(race["grandPrixId"]),
                    "driver_number": to_int(r.get("driverNumber")),
                    "driver_id": r["driverId"],
                    "constructor_id": r["constructorId"],
                    "grid": grid,
                    "pit_lane_start": int(pit_lane),
                    "quali_position": quali_pos.get(r["driverId"]),
                    "finish_position": finish,
                    "finish_status": str(pos_raw),
                    "dnf": int(finish is None),
                    "points": r.get("points") or 0,
                    "reason_retired": r.get("reasonRetired"),
                })
    df = pd.DataFrame(rows)
    df["positions_gained"] = df["grid"] - df["finish_position"]
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--f1db", required=True, help="path to f1db/src/data")
    ap.add_argument("--out", default="data/race_table.csv")
    args = ap.parse_args()

    df = build(Path(args.f1db))
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(df)} driver-race rows, "
          f"{df[['season', 'round']].drop_duplicates().shape[0]} races, "
          f"{df['dnf'].mean():.1%} DNF/DSQ/NC")
