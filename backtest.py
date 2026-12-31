"""Checks the models against past seasons. Run:  python backtest.py"""
import sys

import nba
import nfl
import sources
from common import score, walk_forward


def line(label, s):
    print(f"  {label:<46} {s['games']:>6} games   {s['accuracy']:.1%} right   brier {s['brier']:.4f}")


def run_nfl(offline):
    df = nfl.build(sources.load_nfl(offline))
    last = df.season.max()
    seasons = range(last - 8, last + 1)
    full = walk_forward(df, nfl.FEATURES, seasons)
    print("NFL, seasons", seasons[0], "to", last)
    line("Always pick the home team", score([.501] * len(full), full.home_win))
    line("Team ratings only", (lambda d: score(d.p, d.home_win))(walk_forward(df, ["home", "elo"], seasons)))
    for drop in ("qb", "injuries", "rest"):
        d = walk_forward(df, [f for f in nfl.FEATURES if f != drop], seasons)
        line(f"Full model without {drop}", score(d.p, d.home_win))
    line("FULL MODEL", score(full.p, full.home_win))
    m = full[full.market.notna()]
    line("Full model, games with odds", score(m.p, m.home_win))
    line("Betting market, same games", score(m.market, m.home_win))
    return full


def run_nba(offline):
    raw = sources.load_nba(offline)
    raw["injuries"] = None
    df = nba.build(raw)
    last = df.season.max()
    seasons = range(last - 8, last + 1)
    print("NBA, seasons ending", seasons[0], "to", last)
    full = walk_forward(df, nba.FEATURES_ACTUAL, seasons)
    line("Always pick the home team", score([.501] * len(full), full.home_win))
    for label, f in (("Team ratings only", ["home", "elo"]), ("Ratings + rest", nba.BASE),
                     ("No injury list (last game's absences)", nba.FEATURES_CARRY),
                     ("Knowing exactly who sits (best case)", nba.FEATURES_ACTUAL)):
        d = walk_forward(df, f, seasons)
        line(label, score(d.p, d.home_win))
    return walk_forward(df, nba.FEATURES_CARRY, seasons)


def calibration(d):
    fav = d.p.where(d.p > .5, 1 - d.p)
    hit = (d.p > .5) == (d.home_win == 1)
    print("  When it says...   it was right")
    for lo, hi in ((.5, .6), (.6, .7), (.7, .8), (.8, 1.0)):
        k = (fav >= lo) & (fav < hi)
        if k.sum():
            print(f"    {lo:.0%}-{hi:.0%}: avg {fav[k].mean():.0%}   {hit[k].mean():.0%}  ({k.sum()} games)")
    print("  By season:", "  ".join(f"{s}: {h:.0%}" for s, h in hit.groupby(d.season).mean().items()))


if __name__ == "__main__":
    offline = "--offline" in sys.argv
    for f in (run_nfl, run_nba):
        calibration(f(offline))
