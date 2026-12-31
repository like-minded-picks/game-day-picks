"""Downloads the raw data. Every source here is free and needs no account or key.

  NFL  nflverse (GitHub): schedule + scores, injury reports, rosters, snaps, player stats
  NBA  sportsdataverse (GitHub): schedule + scores, player box scores
  NBA  ESPN's injury list: OFF unless you set USE_ESPN_INJURIES=1 on your own computer.
       ESPN's terms limit automated use to personal use, so the public page leaves it out.

Finished seasons never change, so they are downloaded once and kept in /data.
The current season is downloaded again on every run.
"""
import io
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).parent / "data"
NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
SDV = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
ESPN_NBA_INJURIES = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"

NFL_FIRST = 2013   # first season with full snap counts
NBA_FIRST = 2012   # "2012" means the 2011-12 season

warnings = []      # problems worth showing in the report, filled in as we go


def current_nfl_season(now=None):
    now = now or datetime.now(timezone.utc)
    return now.year if now.month >= 4 else now.year - 1


def current_nba_season(now=None):
    now = now or datetime.now(timezone.utc)
    return now.year + 1 if now.month >= 9 else now.year


def _read(raw, name):
    buf = io.BytesIO(raw)
    return pd.read_csv(buf, low_memory=False) if name.endswith(".csv") else pd.read_parquet(buf)


def fetch(url, refresh, offline=False):
    """Return one file as a table, or None if it has not been published yet."""
    DATA.mkdir(exist_ok=True)
    name = url.rsplit("/", 1)[1]
    path = DATA / name
    if path.exists() and (offline or not refresh):
        return _read(path.read_bytes(), name)
    if offline:
        return None
    try:
        r = requests.get(url, timeout=60)
        if r.status_code == 404:          # e.g. a new season with no games yet
            return _read(path.read_bytes(), name) if path.exists() else None
        r.raise_for_status()
        table = _read(r.content, name)    # check that it opens before we keep it
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(r.content)
        os.replace(tmp, path)
        return table
    except Exception as e:
        if not path.exists():
            raise RuntimeError(f"Could not download {name}, and there is no saved copy: {e}")
        age = (datetime.now().timestamp() - path.stat().st_mtime) / 3600
        warnings.append(f"Could not refresh {name}; used the saved copy from {age:.0f} hours ago.")
        return _read(path.read_bytes(), name)


def _seasons(pattern, first, last, offline):
    parts = [fetch(pattern.format(y=y), refresh=(y == last), offline=offline)
             for y in range(first, last + 1)]
    return pd.concat([p for p in parts if p is not None], ignore_index=True)


def load_nfl(offline=False):
    last = current_nfl_season()
    s = lambda tag, stem: _seasons(f"{NFLVERSE}/{tag}/{stem}_{{y}}.parquet", NFL_FIRST, last, offline)
    return {
        "games": fetch(f"{NFLVERSE}/schedules/games.csv", True, offline),
        "injuries": s("injuries", "injuries"),
        "snaps": s("snap_counts", "snap_counts"),
        "stats": s("stats_player", "stats_player_week"),
        "rosters": s("weekly_rosters", "roster_weekly"),
    }


def load_nba(offline=False):
    last = current_nba_season()
    return {
        "games": _seasons(f"{SDV}/espn_nba_schedules/nba_schedule_{{y}}.parquet", NBA_FIRST, last, offline),
        "box": _seasons(f"{SDV}/espn_nba_player_boxscores/player_box_{{y}}.parquet", NBA_FIRST, last, offline),
        "injuries": nba_injuries(offline) if os.environ.get("USE_ESPN_INJURIES") == "1" else None,
    }


def nba_injuries(offline=False):
    """Today's NBA injury list as {(team name, player name): (status, expected return date)}, or None if unavailable."""
    try:
        if offline:
            raise ConnectionError("offline run")
        r = requests.get(ESPN_NBA_INJURIES, timeout=30)
        r.raise_for_status()
        return parse_nba_injuries(r.json())
    except Exception:
        warnings.append("The live NBA injury list could not be reached, so NBA picks assume that "
                        "whoever missed a team's last game is still out.")
        return None


def parse_nba_injuries(payload):
    out = {}
    for team in payload["injuries"]:
        for item in team["injuries"]:
            back = (item.get("details") or {}).get("returnDate")      # ESPN's estimate, "2027-01-07"
            out[(team["displayName"], item["athlete"]["displayName"])] = (item["status"], back)
    if not out:
        raise ValueError("empty injury list")
    return out
