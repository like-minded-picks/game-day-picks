"""Predicts upcoming NFL and NBA games.   Run:  python predict.py

Each run downloads the latest scores, rosters and injuries, retrains, and writes to /output:
  report.html      the picks, easy to read in a browser
  predictions.csv  the same picks, opens in Excel
  history.csv      every pick made before a game started, and whether it was right

Options:  --days 4    how many days ahead to look (default 7)
          --league NFL  just one league
          --offline     use the saved data, no downloads
"""
import argparse
import os
from pathlib import Path

import pandas as pd

import nba
import nfl
import report
import sources
from common import WinModel

OUT = Path(__file__).parent / "output"
KEY = ["league", "game_id"]


def nfl_table(offline):
    return nfl.build(sources.load_nfl(offline)), nfl.FEATURES


def nba_table(offline):
    raw = sources.load_nba(offline)
    df = nba.build(raw)
    # With a live injury list, use the model trained on who really sat out.
    return df, (nba.FEATURES_ACTUAL if raw["injuries"] is not None else nba.FEATURES_CARRY)


# To add college football or the NHL: write a file like nfl.py and add one line here.
LEAGUES = {"NFL": nfl_table, "NBA": nba_table}


def explain(row, model):
    """The one or two factors that matter most in favor of the pick, in words."""
    sign = 1 if row.p_home > .5 else -1
    pushes = {k: v * sign for k, v in model.pushes(row).items()}
    words = {"home": "home field" if sign > 0 else "", "elo": "stronger results so far", "qb": "quarterback edge",
             "injuries": "healthier lineup", "missing_actual": "healthier lineup", "missing_carry": "healthier lineup",
             "rest": "more rest", "b2b": "opponent played last night"}
    best = sorted((k for k in pushes if pushes[k] > .08 and words[k]), key=lambda k: -pushes[k])
    text = []
    for k in best:
        if words[k] not in text:
            text.append(words[k])
    return ", ".join(text[:2]) or "close to a toss-up"


def predict_league(name, offline, days, now):
    df, features = LEAGUES[name](offline)
    played = df[df.home_win.notna()]
    model = WinModel(features).fit(played)
    # Data that has quietly stopped updating is worse than an error, so say so.
    late = df[df.home_score.isna() & (df.start < now - pd.Timedelta(hours=36)) & (df.start > now - pd.Timedelta(days=14))]
    if len(late):
        sources.warnings.append(f"{name}: {len(late)} recent games have no score yet, so team ratings may be behind.")
    up = df[df.home_score.isna() & (df.start > now) & (df.start < now + pd.Timedelta(days=days))].copy()
    up["league"] = name
    if len(up):
        up["p_home"] = model.predict(up)
        up["pick"] = up.home_team.where(up.p_home > .5, up.away_team)
        up["chance"] = up.p_home.where(up.p_home > .5, 1 - up.p_home)
        up["market_chance"] = up.market.where(up.p_home > .5, 1 - up.market)
        up["why"] = [explain(r, model) for _, r in up.iterrows()]
    results = df[df.home_score.notna()].assign(league=name)[KEY + ["home_team", "away_team", "home_score", "away_score"]]
    return up, results


def update_history(old, picks, results, now):
    """Keep the last pick made before each game started, and grade it once the score is in."""
    cols = KEY + ["start", "away_team", "home_team", "pick", "chance", "market_chance", "predicted_at"]
    new = picks.assign(predicted_at=now.strftime("%Y-%m-%d %H:%M UTC"))[cols].copy()
    new["start"] = new["start"].astype(str)
    if old is not None and len(old):
        old = old.assign(game_id=old.game_id.astype(str))
        new = pd.concat([old[cols], new]).drop_duplicates(KEY, keep="last")
    r = results.assign(game_id=results.game_id.astype(str))
    out = new.merge(r[KEY + ["home_score", "away_score"]], on=KEY, how="left")
    winner = out.home_team.where(out.home_score > out.away_score, out.away_team)
    out["correct"] = (winner == out.pick).map({True: "yes", False: "no"})
    out.loc[out.home_score == out.away_score, "correct"] = "tie"
    out.loc[out.home_score.isna(), "correct"] = ""
    return out.sort_values("start")


def save(path, text):
    """Write to a temporary file first, so an interrupted run never leaves half a file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--days", type=float, default=7)
    a.add_argument("--league", choices=list(LEAGUES))
    a.add_argument("--offline", action="store_true")
    a = a.parse_args()
    now = pd.Timestamp.now(tz="UTC")
    OUT.mkdir(exist_ok=True)

    ups, res = [], []
    for name in ([a.league] if a.league else LEAGUES):
        try:
            u, r = predict_league(name, a.offline, a.days, now)
        except Exception as e:             # one league failing should not stop the other
            sources.warnings.append(f"{name} could not be predicted this time: {e}")
            continue
        ups.append(u)
        res.append(r)
    if not ups:
        raise SystemExit("\n".join(sources.warnings))
    picks = pd.concat([u for u in ups if len(u)] or ups).sort_values("start")
    if not len(picks):
        print("No games in the next", a.days, "days.")
        return
    hist_path = OUT / "history.csv"
    old = pd.read_csv(hist_path, dtype={"game_id": str}) if hist_path.exists() else None
    hist = update_history(old, picks, pd.concat(res), now)

    show = picks.assign(start_ET=picks.start.dt.tz_convert("America/New_York").dt.strftime("%a %b %d %I:%M %p"),
                        chance=(picks.chance * 100).round(1), market_chance=(picks.market_chance * 100).round(1))
    save(OUT / "predictions.csv", show[["league", "start_ET", "away_team", "home_team", "pick", "chance", "market_chance",
                                        "why", "away_out", "home_out", "note"]].to_csv(index=False, lineterminator="\n"))
    save(hist_path, hist.to_csv(index=False, lineterminator="\n"))
    save(OUT / "report.html", report.render(picks, hist, sources.warnings, now))
    print(show[["league", "start_ET", "away_team", "home_team", "pick", "chance", "market_chance", "why"]].to_string(index=False))
    for w in sources.warnings:
        print("NOTE:", w)
    print("\nSaved to", OUT)


if __name__ == "__main__":
    main()
