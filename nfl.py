"""NFL: turns raw data into one row per game, with only what was known before kickoff."""
import math
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from common import Elo

NAME = "NFL"
FEATURES = ["home", "elo", "qb", "injuries", "rest"]
TEAM_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU",
            "SL": "LA", "LAR": "LA", "JAC": "JAX", "WSH": "WAS"}
# How likely a listed player is to miss the game.
MISS_CHANCE = {"Out": 1.0, "Doubtful": 1.0, "Questionable": 0.3}
QB_PRIOR, QB_PRIOR_PLAYS, QB_DECAY = -0.10, 150, 0.97   # an unknown QB is rated as a backup


def _margin_mult(margin, winner_diff):
    return math.log(margin + 1) * 2.2 / (winner_diff * 0.001 + 2.2) if margin else 1.0


def build(raw, now=None):
    games = raw["games"].copy()
    for c in ("home_team", "away_team"):
        games[c] = games[c].replace(TEAM_FIX)
    games["start"] = (pd.to_datetime(games.gameday + " " + games.gametime.fillna("13:00"))
                      .dt.tz_localize("America/New_York").dt.tz_convert("UTC"))
    games = games.sort_values(["start", "game_id"])

    # --- Who was hurt: (season, week, team) -> {player id: chance of missing the game}
    roster = raw["rosters"].assign(team=lambda d: d.team.replace(TEAM_FIX))
    to_gsis = roster.dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id").set_index("pfr_id").gsis_id
    miss = defaultdict(dict)
    reserve = roster[roster.status == "RES"].dropna(subset=["gsis_id"])
    for s, w, t, pid in zip(reserve.season, reserve.week, reserve.team, reserve.gsis_id):
        miss[(s, w, t)][pid] = 1.0
    inj = raw["injuries"].assign(team=lambda d: d.team.replace(TEAM_FIX))
    listed = inj[inj.report_status.isin(MISS_CHANCE)]
    final_status = set(zip(listed.season, listed.week, listed.team))
    for s, w, t, pid, st in zip(listed.season, listed.week, listed.team, listed.gsis_id, listed.report_status):
        miss[(s, w, t)][pid] = max(miss[(s, w, t)].get(pid, 0), MISS_CHANCE[st])
    last_week = roster.groupby("season").week.max().to_dict()

    # --- How much each player plays: game + team -> [(id, name, position, share of snaps)]
    snaps = raw["snaps"].assign(team=lambda d: d.team.replace(TEAM_FIX))
    snaps = snaps[snaps.position != "QB"].copy()
    snaps["pid"] = snaps.pfr_player_id.map(to_gsis)
    snaps["share"] = snaps[["offense_pct", "defense_pct"]].max(axis=1)
    snaps = snaps[(snaps.share > .1) & snaps.pid.notna()]
    played = defaultdict(list)
    for g, t, pid, name, pos, sh in zip(snaps.game_id, snaps.team, snaps.pid, snaps.player, snaps.position, snaps.share):
        played[(g, t)].append((pid, name, pos, sh))

    # --- Quarterback results: points added per play, by game
    st = raw["stats"]
    qb = st[(st.position == "QB")].copy()
    qb["epa"] = qb.passing_epa.fillna(0) + qb.rushing_epa.fillna(0)
    qb["plays"] = qb.attempts.fillna(0) + qb.sacks_suffered.fillna(0) + qb.carries.fillna(0)
    qb_games = defaultdict(list)
    for s, w, pid, epa, n in zip(qb.season, qb.week, qb.player_id, qb.epa, qb.plays):
        qb_games[(s, w)].append((pid, epa, n))

    elo = Elo(k=20, home_edge=48, carryover=2 / 3, margin_mult=_margin_mult)
    qb_num, qb_den = defaultdict(float), defaultdict(float)
    qb_usual, last_qb = {}, {}
    recent = defaultdict(lambda: deque(maxlen=8))       # each team's last 8 games of snaps
    usual_hurt = {}
    rows, seen_weeks = [], set()

    def qb_value(pid):
        return (qb_num[pid] + QB_PRIOR * QB_PRIOR_PLAYS) / (qb_den[pid] + QB_PRIOR_PLAYS)

    def learn_qbs(week_key):
        if week_key in seen_weeks:
            return
        seen_weeks.add(week_key)
        for pid, epa, n in qb_games[week_key]:
            qb_num[pid] = QB_DECAY * qb_num[pid] + epa
            qb_den[pid] = QB_DECAY * qb_den[pid] + n

    prev = None
    for g in games.itertuples():
        elo.start_season(g.season)
        if prev and prev != (g.season, g.week):
            learn_qbs(prev)                               # only finished weeks count
        prev = (g.season, g.week)
        neutral = g.location == "Neutral"
        is_played = not pd.isna(g.home_score)
        side = {}
        for ha in ("home", "away"):
            team = getattr(g, f"{ha}_team")
            week = min(g.week, last_week.get(g.season, g.week)) if not is_played else g.week
            # Injury list: this week's if it exists. Long-term reserve comes from the latest roster.
            hurt = miss.get((g.season, week, team), {})
            pid, qb_name, qb_note = getattr(g, f"{ha}_qb_id"), getattr(g, f"{ha}_qb_name"), ""
            if pd.isna(pid):
                pid, qb_name = last_qb.get(team, (None, "Unknown"))
                qb_note = "QB not confirmed"
            value = qb_value(pid)
            if not is_played and hurt.get(pid, 0) >= 1:
                value, qb_note = QB_PRIOR, "listed QB is out"
            # Snap shares of the regulars who are expected to miss this game
            share = defaultdict(list)
            for game in recent[team]:
                for p, name, pos, sh in game:
                    share[(p, name, pos)].append(sh)
            lost = [(np.mean(v) * min(1, len(v) / 3) * hurt[p], name, pos, hurt[p])
                    for (p, name, pos), v in share.items() if p in hurt]
            side[ha] = {
                "team": team, "pid": pid, "qb_name": qb_name, "qb_note": qb_note, "value": value,
                "qb_delta": value - qb_usual.get(team, value),
                "hurt": sum(x[0] for x in lost),
                "names": [f"{n} ({p})" for v, n, p, c in sorted(lost, reverse=True) if c == 1 and v > .4],
                "final": (g.season, g.week, team) in final_status,
            }
            side[ha]["hurt_delta"] = side[ha]["hurt"] - usual_hurt.get(team, side[ha]["hurt"])
        h, a = side["home"], side["away"]
        if g.season >= 2013:
            rows.append({
                "game_id": g.game_id, "season": g.season, "week": g.week, "start": g.start,
                "home_team": h["team"], "away_team": a["team"], "neutral": neutral,
                "home_score": g.home_score, "away_score": g.away_score,
                "home_win": np.nan if not is_played or g.home_score == g.away_score
                            else float(g.home_score > g.away_score),
                "home": 0.0 if neutral else 1.0,
                "elo": elo.get(h["team"]) - elo.get(a["team"]),
                "qb": h["qb_delta"] - a["qb_delta"],
                "injuries": h["hurt_delta"] - a["hurt_delta"],
                "rest": float(np.clip(g.home_rest - g.away_rest, -7, 7)),
                "market": market_prob(g.home_moneyline, g.away_moneyline),
                "home_out": ", ".join(h["names"][:4]), "away_out": ", ".join(a["names"][:4]),
                "home_key": h["qb_name"], "away_key": a["qb_name"],
                "note": note(g, h, a) if not is_played else "",
            })
        if is_played:
            elo.update(h["team"], a["team"], g.home_score - g.away_score, neutral)
            for s in (h, a):
                t = s["team"]
                qb_usual[t] = s["value"] if t not in qb_usual else .85 * qb_usual[t] + .15 * s["value"]
                usual_hurt[t] = s["hurt"] if t not in usual_hurt else .85 * usual_hurt[t] + .15 * s["hurt"]
                last_qb[t] = (s["pid"], s["qb_name"])
                if played.get((g.game_id, t)):
                    recent[t].append(played[(g.game_id, t)])
    return pd.DataFrame(rows)


def note(g, h, a):
    bits = [f"{s['team']}: {s['qb_note']}" for s in (a, h) if s["qb_note"]]
    waiting = [s["team"] for s in (a, h) if not s["final"]]
    if waiting:
        bits.append("final injury status not posted for " + " and ".join(waiting))
    return "; ".join(bits)


def market_prob(home_ml, away_ml):
    """Betting odds as a home win chance, with the bookmaker's cut removed. For comparison only."""
    if pd.isna(home_ml) or pd.isna(away_ml):
        return np.nan
    f = lambda m: -m / (-m + 100) if m < 0 else 100 / (m + 100)
    return f(home_ml) / (f(home_ml) + f(away_ml))
