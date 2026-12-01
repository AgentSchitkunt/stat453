"""Clean MikCil team radio, join to the F1DB race table, and build per driver-race features.

Writes data/radio_messages_clean.csv (one row per message) and data/model_table.csv.
Messages sent after the winner finishes are dropped to avoid result leakage.
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

REPO = "datasets/MikCil/f1-team-radio"
META_COLS = ["id", "driver_id", "racing_number", "grand_prix", "race_id",
             "session_date", "message_timestamp", "transcription"]

# jolpica start time is off by an hour for the 2020 Eifel GP (actual 12:10 UTC)
START_OVERRIDES = {"2020-10-11": "2020-10-11T12:10:00Z"}
GP_ALIASES = {"Mexico City Grand Prix": "Mexican Grand Prix"}


def load_meta(cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_parquet(cache)
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    fs = HfFileSystem()
    files = fs.glob(f"{REPO}/**/*.parquet")
    if not files:
        files = fs.glob(f"{REPO}@refs%2Fconvert%2Fparquet/**/*.parquet")
    if not files:
        raise SystemExit("no parquet files found in MikCil repo")

    parts = []
    for f in files:
        with fs.open(f) as fh:
            pf = pq.ParquetFile(fh)
            cols = [c for c in META_COLS if c in pf.schema_arrow.names]
            parts.append(pf.read(columns=cols).to_pandas())  # skip audio column
    df = pd.concat(parts, ignore_index=True)
    missing = set(META_COLS) - set(df.columns)
    if missing:
        raise SystemExit(f"missing columns: {missing}")
    df.to_parquet(cache, index=False)
    return df


def fill_start_times(races: pd.DataFrame, cache: Path):
    """Fill race start times for pre-2024 seasons from the jolpica (Ergast) API."""
    starts = json.loads(cache.read_text()) if cache.exists() else {}
    need = sorted(races.loc[races.race_start_utc.isna(), "season"].unique())
    for season in need:
        if str(season) in starts:
            continue
        url = f"https://api.jolpi.ca/ergast/f1/{season}/races.json?limit=100"
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                data = json.load(r)
        except Exception as e:
            print(f"failed to fetch {season} start times: {e}")
            continue
        starts[str(season)] = {
            race["date"]: f"{race['date']}T{race['time']}"
            for race in data["MRData"]["RaceTable"]["Races"] if "time" in race}
        time.sleep(0.5)
    cache.write_text(json.dumps(starts, indent=1))

    def lookup(row):
        if isinstance(row.race_start_utc, str):
            return row.race_start_utc
        return starts.get(str(row.season), {}).get(row.race_date)

    races = races.copy()
    races["race_start_utc"] = races.apply(lookup, axis=1)
    return races, starts


NUM_WORDS = r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|" \
            r"fifteen|twenty|thirty|forty|fifty|hundred|zero|niner)\b"
INSTRUCTION = r"\b(?:box|push|mode|strat|lift|coast|stay out|target|delta|manage|" \
              r"save|overtake|drs|brake bias|tyres?|tires?|pit|switch|plan [a-z])\b"
ACK = r"\b(?:copy|understood|roger|okay|ok|yeah|yes|affirm|got it)\b"
FRUSTRATION = r"\b(?:fuck\w*|f\*+|shit|damn|bloody|unbelievable|ridiculous|" \
              r"what are you doing|why|seriously|come on)\b"


def message_features(text: pd.Series) -> pd.DataFrame:
    t = text.fillna("").str.lower()
    out = pd.DataFrame(index=text.index)
    out["n_words"] = t.str.split().str.len()
    out["n_sentences"] = t.str.count(r"[.!?]+").clip(lower=1)
    out["n_numbers"] = t.str.count(r"\d+(?:[.,]\d+)?") + t.str.count(NUM_WORDS)
    out["n_instructions"] = t.str.count(INSTRUCTION)
    # pieces of information per message, following Cardosi (1993)
    out["info_units"] = out["n_numbers"] + out["n_instructions"]
    out["is_complex"] = (out["info_units"] >= 5).astype(int)
    out["is_question"] = t.str.contains(r"\?").astype(int)
    out["has_ack"] = t.str.contains(ACK).astype(int)
    out["has_frustration"] = t.str.contains(FRUSTRATION).astype(int)
    return out


AGG = {
    "n_msgs": ("id", "count"),
    "mean_words": ("n_words", "mean"),
    "max_words": ("n_words", "max"),
    "mean_info_units": ("info_units", "mean"),
    "share_complex": ("is_complex", "mean"),
    "share_questions": ("is_question", "mean"),
    "share_ack": ("has_ack", "mean"),
    "share_frustration": ("has_frustration", "mean"),
    "mean_numbers": ("n_numbers", "mean"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--race-table", default="data/race_table.csv")
    ap.add_argument("--meta", default="data/radio_meta.parquet")
    ap.add_argument("--starts-cache", default="data/race_starts.json")
    ap.add_argument("--outdir", default="data")
    args = ap.parse_args()
    out = Path(args.outdir)

    races = pd.read_csv(args.race_table)
    radio = load_meta(Path(args.meta))
    print(f"{len(radio)} messages, {radio.race_id.nunique()} races")

    race_info = races.drop_duplicates(["season", "round"])[
        ["season", "round", "race_date", "grand_prix_name", "race_start_utc",
         "winner_race_seconds"]]
    race_info, starts = fill_start_times(race_info, Path(args.starts_cache))

    # join on season + GP name; dates differ between sources for some races
    # (local vs UTC date, e.g. 2024 Las Vegas)
    radio["mik_date"] = radio["session_date"].astype(str).str[:10]
    radio["season"] = radio["race_id"].astype(str).str[:4].astype(int)
    radio["gp_name"] = (radio["grand_prix"].astype(str)
                        .str.replace(r"^\d{4} ", "", regex=True).replace(GP_ALIASES))
    radio["driver_number"] = pd.to_numeric(radio["racing_number"], errors="coerce")
    radio["ts"] = pd.to_datetime(radio["message_timestamp"], utc=True, format="ISO8601")
    radio = radio.merge(
        race_info.rename(columns={"grand_prix_name": "gp_name"}),
        on=["season", "gp_name"], how="left")
    no_race = radio["round"].isna()
    print(f"unmatched messages: {no_race.sum()}")
    radio = radio[~no_race].copy()
    radio["round"] = radio["round"].astype(int)

    def start_for(row):
        for d in (row.race_date, row.mik_date):
            if d in START_OVERRIDES:
                return START_OVERRIDES[d]
        if isinstance(row.race_start_utc, str):
            return row.race_start_utc
        return starts.get(str(row.season), {}).get(row.mik_date)

    keys = radio.drop_duplicates(["season", "round"])
    start_map = {(r.season, r["round"]): start_for(r) for _, r in keys.iterrows()}
    radio["race_start"] = pd.to_datetime(
        [start_map[(s, r)] for s, r in zip(radio["season"], radio["round"])], utc=True)
    radio["race_end"] = radio["race_start"] + pd.to_timedelta(
        radio["winner_race_seconds"], unit="s")

    # flag races where the start time is likely an hour late
    win = radio.groupby(["season", "round"]).agg(
        first=("ts", "min"), last=("ts", "max"),
        start=("race_start", "first"), end=("race_end", "first"))
    sus = win[((win["last"] - win["end"]).dt.total_seconds() < -15 * 60) &
              ((win["first"] - win["start"]).dt.total_seconds() < -50 * 60)]
    if len(sus):
        print("check start times for:\n", sus)

    bad_num = radio["driver_number"].isna()
    if bad_num.any():
        print(f"non-numeric racing_number: {bad_num.sum()}")
        radio = radio[~bad_num]
    radio["driver_number"] = radio["driver_number"].astype(int)

    # drop messages without a race window and post-race messages
    radio = radio[radio["race_end"].notna()]
    pre = len(radio)
    radio = radio[radio["ts"] <= radio["race_end"]]
    print(f"dropped {pre - len(radio)} post-race messages, kept {len(radio)}")

    radio = pd.concat([radio, message_features(radio["transcription"])], axis=1)
    radio["race_date"] = radio["mik_date"]
    keep = ["id", "season", "round", "race_date", "driver_number", "driver_id",
            "ts", "transcription"] + list(message_features(pd.Series([""])).columns) + \
           ["race_start", "race_end"]
    radio[keep].to_csv(out / "radio_messages_clean.csv", index=False)

    agg = radio.groupby(["season", "round", "driver_number"]).agg(**AGG).reset_index()
    table = races.merge(agg, on=["season", "round", "driver_number"], how="left")
    table["n_msgs"] = table["n_msgs"].fillna(0).astype(int)
    table["has_radio"] = (table["n_msgs"] > 0).astype(int)
    table.to_csv(out / "model_table.csv", index=False)

    print(f"driver-races with radio: {table.has_radio.sum()}/{len(table)}")
    print(table.groupby("season").has_radio.mean().round(2).to_string())


if __name__ == "__main__":
    main()
