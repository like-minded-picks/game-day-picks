"""The parts that the NFL and NBA models share: team ratings, the win-probability model, scoring."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


class Elo:
    """A running strength rating for every team. 1500 is average.

    After each game the winner takes points from the loser: more for a big win or an upset.
    Between seasons every team slides part of the way back to average.
    """

    def __init__(self, k, home_edge, carryover, margin_mult):
        self.k, self.home_edge, self.carryover, self.margin_mult = k, home_edge, carryover, margin_mult
        self.rating, self.season = {}, None

    def get(self, team):
        return self.rating.get(team, 1500.0)

    def start_season(self, season):
        if self.season is not None and season != self.season:
            self.rating = {t: 1500 + self.carryover * (r - 1500) for t, r in self.rating.items()}
        self.season = season

    def update(self, home, away, margin, neutral):
        diff = self.get(home) - self.get(away) + (0 if neutral else self.home_edge)
        expected = 1 / (1 + 10 ** (-diff / 400))
        actual = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
        winner_diff = diff if margin >= 0 else -diff
        change = self.k * self.margin_mult(abs(margin), winner_diff) * (actual - expected)
        self.rating[home] = self.get(home) + change
        self.rating[away] = self.get(away) - change


class WinModel:
    """Logistic regression: turns the home-minus-away differences into a home win probability."""

    def __init__(self, features):
        self.features = features

    def fit(self, df):
        x = df[self.features].to_numpy(float)
        self.scale = x.std(axis=0)
        self.scale[self.scale == 0] = 1
        # No intercept: home advantage is its own column, so neutral-site games get none.
        self.lr = LogisticRegression(fit_intercept=False, max_iter=1000)
        self.lr.fit(x / self.scale, df["home_win"].astype(int))
        return self

    def predict(self, df):
        return self.lr.predict_proba(df[self.features].to_numpy(float) / self.scale)[:, 1]

    def pushes(self, row):
        """How far each factor pushes toward the home team (+) or the away team (-)."""
        x = row[self.features].to_numpy(float) / self.scale
        return dict(zip(self.features, x * self.lr.coef_[0]))


def score(p, won):
    """accuracy: share of winners picked. brier: error of the probabilities (lower is better; 0.25 = coin flip)."""
    p, won = np.asarray(p, float), np.asarray(won, float)
    return {"games": len(p), "accuracy": float(((p > .5) == (won > .5)).mean()),
            "brier": float(((p - won) ** 2).mean())}


def walk_forward(df, features, test_seasons):
    """Predict each season using only the seasons before it, the way it would have worked live."""
    out = []
    played = df[df.home_win.notna()]
    for s in test_seasons:
        train, test = played[played.season < s], played[played.season == s]
        if len(test):
            out.append(test.assign(p=WinModel(features).fit(train).predict(test)))
    return pd.concat(out)
