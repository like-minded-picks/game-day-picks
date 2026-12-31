"""NBA: turns raw data into one row per game, with only what was known before tip-off.

"missing" measures how much player value each team is without. It is worked out three ways:
  missing_actual  who really sat out (stands in for a good injury report just before tip-off)
  missing_carry   assume whoever missed the last game is still out (used if there is no injury list)
"""
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from common import Elo

NAME = "NBA"
BASE = ["home", "elo", "rest", "b2b"]
FEATURES_ACTUAL = BASE + ["missing_actual"]
FEATURES_CARRY = BASE + ["missing_carry"]
# ESPN's words -> chance of sitting out
MISS_CHANCE = {"Out": 1.0, "Doubtful": 1.0, "Suspension": 1.0, "Questionable": 0.5, "Day-To-Day": 0.5}
REPLACEMENT = 0.30     # value per minute of an easily replaced player


def miss_chance(entry, start):
    """Chance that a listed player sits out a game, given their status and expected return date."""
    if entry is None:
        return 0.0
    status, back = entry
    chance = MISS_CHANCE.get(status, 0.0)
    if back:
        game_day = start.tz_convert("America/New_York").strftime("%Y-%m-%d")
        if game_day > back:
            return 0.0                 # expected to be back by then
        if game_day == back:
            return min(chance, 0.5)    # could go either way on the return day
    return chance


def _margin_mult(margin, winner_diff):
    return (margin + 3) ** 0.8 / (7.5 + 0.006 * winner_diff)


def build(raw, now=None):
    now = now or pd.Timestamp.now(tz="UTC")
    games = raw["games"].copy()
    games["start"] = pd.to_datetime(games["date"], utc=True)
    games = games[games.season_type.isin([2, 3, 5]) & (games.type_abbreviation != "ALLSTAR")]
    regular = games[games.season_type == 2]
    counts = pd.concat([regular.home_id, regular.away_id]).value_counts()
    real = set(counts[counts > 60].index)               # drops exhibition teams
    games = games[games.home_id.isin(real) & games.away_id.isin(real)]
    games = games[games.status_type_name.isin(["STATUS_FINAL", "STATUS_SCHEDULED"])]
    games = games.drop_duplicates("game_id").sort_values(["start", "game_id"])

    # --- Box scores: one number per player per game (Hollinger "game score")
    b = raw["box"].copy()
    num = lambda c: pd.to_numeric(b[c], errors="coerce").fillna(0)
    b["min"] = num("minutes")
    b["gs"] = (num("points") + .4 * num("field_goals_made") - .7 * num("field_goals_attempted")
               - .4 * (num("free_throws_attempted") - num("free_throws_made")) + .7 * num("offensive_rebounds")
               + .3 * num("defensive_rebounds") + num("steals") + .7 * num("assists") + .7 * num("blocks")
               - .4 * num("fouls") - num("turnovers"))
    bench = b.reason.fillna("").str.upper().str.contains("COACH") if "reason" in b else False
    b["healthy"] = (b["min"] > 0) | bench
    box = defaultdict(list)
    for g, t, pid, name, m, gs, ok in zip(b.game_id.astype(int), b.team_id.astype(int), b.athlete_id,
                                          b.athlete_display_name, b["min"], b.gs, b.healthy):
        box[(g, t)].append((pid, name, m, gs, ok))

    elo = Elo(k=20, home_edge=75, carryover=0.75, margin_mult=_margin_mult)
    mins, gsum, msum, name_of, team_of = {}, defaultdict(float), defaultdict(float), {}, {}
    window = defaultdict(lambda: deque(maxlen=15))      # who played in each team's last 15 games
    last_absent, usual_missing, last_start = defaultdict(set), defaultdict(float), {}
    season = None
    report = raw.get("injuries")
    rows = []

    def worth(pid):
        """Expected minutes x value per minute above a replacement player."""
        rate = (gsum[pid] + REPLACEMENT * 200) / (msum[pid] + 200)
        return mins.get(pid, 0) * max(rate - REPLACEMENT, 0)

    for g in games.itertuples():
        if g.season != season:
            season = g.season
            window.clear(); last_absent.clear(); usual_missing.clear()
        elo.start_season(g.season)
        is_played = g.status_type_name == "STATUS_FINAL"
        gid, neutral = int(g.game_id), bool(g.neutral_site)
        s = {}
        for ha in ("home", "away"):
            t = int(getattr(g, f"{ha}_id"))
            pool = {p for game in window[t] for p in game if team_of.get(p) == t}
            lines = box.get((gid, t), [])
            healthy = {x[0] for x in lines if x[4]}
            carry = last_absent[t] & pool
            if is_played:
                absent = {p: 1.0 for p in pool - healthy} if healthy else {}
            elif report is not None:
                full = getattr(g, f"{ha}_display_name")
                absent = {p: miss_chance(report.get((full, name_of[p])), g.start) for p in pool}
            else:
                absent = {p: 1.0 for p in carry}
            lost = {p: worth(p) * c for p, c in absent.items() if c}
            rest = (g.start - last_start[t]).total_seconds() / 86400 if t in last_start else 5
            top = sorted((p for p in lost if absent[p] == 1), key=lambda p: -lost[p])
            s[ha] = {
                "t": t, "actual": sum(lost.values()) - usual_missing[t],
                "carry": sum(worth(p) for p in carry) - usual_missing[t],
                "raw": sum(lost.values()), "absent": set(absent), "rest": min(rest, 4), "b2b": float(rest < 1.4),
                "healthy": healthy, "lines": lines, "out": ", ".join(name_of[p] for p in top[:4] if lost[p] > 1.5),
            }
        h, a = s["home"], s["away"]
        rows.append({
            "game_id": str(gid), "season": int(g.season), "start": g.start,
            "home_team": g.home_abbreviation, "away_team": g.away_abbreviation, "neutral": neutral,
            "home_score": float(g.home_score) if is_played else np.nan,
            "away_score": float(g.away_score) if is_played else np.nan,
            "home_win": float(float(g.home_score) > float(g.away_score)) if is_played else np.nan,
            "home": 0.0 if neutral else 1.0, "elo": elo.get(h["t"]) - elo.get(a["t"]),
            "rest": h["rest"] - a["rest"], "b2b": h["b2b"] - a["b2b"],
            "missing_actual": h["actual"] - a["actual"], "missing_carry": h["carry"] - a["carry"],
            "market": np.nan, "home_out": h["out"], "away_out": a["out"], "home_key": "", "away_key": "",
            "note": "",
        })
        last_start[h["t"]] = last_start[a["t"]] = g.start
        if not is_played:
            continue
        elo.update(h["t"], a["t"], float(g.home_score) - float(g.away_score), neutral)
        for x in (h, a):
            t = x["t"]
            if not x["healthy"]:
                continue                                 # box score missing: learn nothing
            for pid, name, m, gs, ok in x["lines"]:
                name_of[pid], team_of[pid] = name, t
                if m > 0:
                    mins[pid] = m if pid not in mins else .85 * mins[pid] + .15 * m
                    gsum[pid] = .97 * gsum[pid] + gs
                    msum[pid] = .97 * msum[pid] + m
            window[t].append({p[0] for p in x["lines"] if p[2] > 0})
            last_absent[t] = x["absent"]
            usual_missing[t] = .9 * usual_missing[t] + .1 * x["raw"]
    return pd.DataFrame(rows)
