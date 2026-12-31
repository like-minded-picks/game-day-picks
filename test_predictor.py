"""Quick checks. Run:  python -m pytest test_predictor.py   (needs one normal run first, for the data)"""
import numpy as np
import pandas as pd
import pytest

import nba
import nfl
import predict
import sources


@pytest.fixture(scope="module")
def raw_nba():
    return sources.load_nba(offline=True)


def test_nfl_never_sees_the_result_it_is_predicting():
    raw = sources.load_nfl(offline=True)
    a = nfl.build(raw).set_index("game_id")
    g = raw["games"].copy()
    s, w = 2025, 10
    this_week = (g.season == s) & (g.week == w)
    g.loc[this_week, ["home_score", "away_score"]] = g.loc[this_week, ["away_score", "home_score"]].to_numpy()
    b = nfl.build({**raw, "games": g}).set_index("game_id")
    ids = a[(a.season == s) & (a.week == w)].index
    assert (a.loc[ids, "home_win"] != b.loc[ids, "home_win"]).any()
    pd.testing.assert_frame_equal(a.loc[ids, nfl.FEATURES], b.loc[ids, nfl.FEATURES])


def test_nba_never_sees_the_result_and_live_injuries_matter(raw_nba):
    a = nba.build({**raw_nba, "injuries": None}).set_index("game_id")
    g = raw_nba["games"].copy()
    final = g[g.status_type_name == "STATUS_FINAL"]
    last = final.sort_values("date").iloc[-1].game_id
    hit = g.game_id == last
    g.loc[hit, ["home_score", "away_score"]] = g.loc[hit, ["away_score", "home_score"]].to_numpy()
    b = nba.build({**raw_nba, "games": g}).set_index("game_id")
    pd.testing.assert_series_equal(a.loc[str(last), nba.FEATURES_ACTUAL], b.loc[str(last), nba.FEATURES_ACTUAL])

    # Put one team's top scorer on the injury list: only that team's games should shift against it.
    up = g[g.status_type_name == "STATUS_SCHEDULED"].sort_values("date").iloc[0]
    box = raw_nba["box"]
    mine = box[(box.season == box.season.max()) & (box.team_display_name == up.home_display_name)]
    star = mine.assign(p=pd.to_numeric(mine.points)).groupby("athlete_display_name").p.sum().idxmax()
    healthy = nba.build({**raw_nba, "injuries": {("x", "y"): ("Out", None)}}).set_index("game_id")
    hurt = nba.build({**raw_nba, "injuries": {(up.home_display_name, star): ("Out", None)}}).set_index("game_id")
    gid = str(up.game_id)
    assert hurt.loc[gid, "missing_actual"] > healthy.loc[gid, "missing_actual"] + 1
    assert star in hurt.loc[gid, "home_out"]


def test_injury_list_format():
    payload = {"injuries": [{"displayName": "Boston Celtics", "injuries": [
        {"athlete": {"displayName": "A Player"}, "status": "Out"}]}]}
    assert sources.parse_nba_injuries(payload) == {("Boston Celtics", "A Player"): ("Out", None)}
    with pytest.raises(ValueError):
        sources.parse_nba_injuries({"injuries": []})


def test_history_keeps_pregame_pick_and_grades_it():
    now = pd.Timestamp("2026-12-31", tz="UTC")
    pick = pd.DataFrame([dict(league="NBA", game_id="1", start=now, away_team="A", home_team="B", pick="B",
                              chance=.6, market_chance=np.nan)])
    none = pd.DataFrame(columns=["league", "game_id", "home_team", "away_team", "home_score", "away_score"])
    h = predict.update_history(None, pick, none, now)
    assert h.correct.tolist() == [""]
    done = pd.DataFrame([dict(league="NBA", game_id="1", home_team="B", away_team="A", home_score=90., away_score=99.)])
    h = predict.update_history(h, pick.iloc[:0], done, now)
    assert h.pick.tolist() == ["B"] and h.correct.tolist() == ["no"]


def test_page_escapes_text_and_shows_results():
    import report
    now = pd.Timestamp("2026-12-31", tz="UTC")
    base = dict(league="NBA", start=now, away_team="SA", home_team="CHA", neutral=False, p_home=.4, market=np.nan,
                why="</script><b>x", away_key="", home_key="", away_out="", home_out="", note="")
    hist = pd.DataFrame([dict(league="NBA", start=str(now), away_team="SA", home_team="CHA", pick="SA", chance=.6,
                              home_score=90., away_score=99., correct="yes")])
    page = report.render(pd.DataFrame([base]), hist, [], now)
    assert "</script><b>" not in page and "Spurs 99, Hornets 90" in page


def test_injured_player_counts_only_until_expected_back():
    t = lambda d: pd.Timestamp(d + " 20:00", tz="America/New_York").tz_convert("UTC")
    chances = [nba.miss_chance(("Out", "2027-01-04"), t(d)) for d in ("2027-01-03", "2027-01-04", "2027-01-05")]
    assert chances == [1.0, 0.5, 0.0] and nba.miss_chance(None, t("2027-01-03")) == 0
