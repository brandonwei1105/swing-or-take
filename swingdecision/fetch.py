"""Download pitch-level data from Baseball Savant, one file per month. Rerun to resume."""
import calendar
import re
import pandas as pd
from .config import COLUMNS, DATA, EXTRA


def fetch(seasons):
    from pybaseball import statcast
    DATA.mkdir(exist_ok=True)
    today = pd.Timestamp.today().normalize()
    for year in seasons:
        for month in range(3, 11):
            path = DATA / f"statcast_{year}_{month:02d}.parquet"
            start = pd.Timestamp(year, month, 1)
            end = pd.Timestamp(year, month, calendar.monthrange(year, month)[1])
            if path.exists() or start > today:
                continue
            print(f"Downloading {year}-{month:02d} ...")
            df = statcast(f"{start:%Y-%m-%d}", f"{min(end, today):%Y-%m-%d}")
            if df is None or df.empty:
                print("  no data, skipped")
                continue
            missing = [c for c in COLUMNS if c not in df.columns]
            if missing:
                raise RuntimeError(f"Savant changed its columns; missing: {missing}")
            df = df.loc[df["game_type"] == "R", COLUMNS + [c for c in EXTRA if c in df.columns]]
            if end >= today:
                print("  month not over yet, not saved (so a partial file is never reused)")
                continue
            df.to_parquet(path, index=False)


def load_raw(seasons):
    files = [f for y in seasons for f in sorted(DATA.glob(f"statcast_{y}_*.parquet"))]
    if not files:
        raise SystemExit("No data in data/. Run this first: python run.py fetch")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def hitter_names(ids):
    from pybaseball import playerid_reverse_lookup
    t = playerid_reverse_lookup([int(i) for i in ids], key_type="mlbam")
    return {int(r.key_mlbam): nice_name(r.name_first, r.name_last) for r in t.itertuples()}


def nice_name(first, last):
    """The register is lower case: 'jj' -> 'J.J.', 'mcgonigle' -> 'McGonigle'."""
    first, last = str(first).title(), str(last).title()
    if len(first) == 2 and first.lower() in {"jj", "cj", "aj", "tj", "jt", "jp", "jd", "dj", "pj", "bj", "rj", "jc", "cc", "jb", "mj", "kj", "tk"}:
        first = f"{first[0]}.{first[1].upper()}."
    return re.sub(r"\bMc([a-z])", lambda m: "Mc" + m[1].upper(), f"{first} {last}")
