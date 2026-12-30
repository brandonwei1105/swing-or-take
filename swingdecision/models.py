"""Three XGBoost models: called strike, swing outcome, and contact quality on balls in play."""
import numpy as np
from xgboost import XGBClassifier, XGBRegressor
from .data import FEATURES

COMMON = dict(tree_method="hist", learning_rate=0.06, subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
              random_state=7)


class League:
    """League-average models: they do not know who is batting."""

    def __init__(self, quick=False):
        k = 0.4 if quick else 1.0
        self.cs = XGBClassifier(n_estimators=int(350 * k), max_depth=5, min_child_weight=20, **COMMON)
        self.sw = XGBClassifier(n_estimators=int(600 * k), max_depth=6, min_child_weight=40,
                                objective="multi:softprob", **COMMON)
        self.xw = XGBRegressor(n_estimators=int(200 * k), max_depth=4, min_child_weight=150, **COMMON)

    def fit(self, d):
        # The called zone moves from year to year, so learn it from the latest season only.
        t = d[(d["swing"] == 0) & (d["game_year"] == d["game_year"].max())]
        self.cs.fit(t[FEATURES], (t["kind"] == "called").astype(int))
        s = d[d["swing"] == 1]
        self.sw.fit(s[FEATURES], s["kind"].map({"whiff": 0, "foul": 1, "inplay": 2}))
        c = d[(d["kind"] == "inplay") & d["xw"].notna()]
        self.xw.fit(c[FEATURES], c["xw"])
        return self

    def predict(self, d):
        """Each row: [p_cs, p_whiff, p_foul (share of all swings), xwOBA if put in play]."""
        X = d[FEATURES]
        p = self.sw.predict_proba(X)
        out = np.column_stack([self.cs.predict_proba(X)[:, 1], p[:, 0], p[:, 1], self.xw.predict(X)])
        return out.astype(float)


def swing_rate(d, quick=False, folds=3):
    """How often a league-average hitter swings at each pitch (cross-fitted by game)."""
    fold, out = d["game_pk"].to_numpy() % folds, np.zeros(len(d))
    for f in range(folds):
        m = XGBClassifier(n_estimators=120 if quick else 300, max_depth=6, min_child_weight=40, **COMMON)
        m.fit(d.loc[fold != f, FEATURES], d.loc[fold != f, "swing"])
        out[fold == f] = m.predict_proba(d.loc[fold == f, FEATURES])[:, 1]
    return out


def cross_predict(d, quick=False, folds=3):
    """Cross-fitting: each game is predicted by a model that never saw it, so residuals stay honest."""
    fold = d["game_pk"].to_numpy() % folds
    out = np.zeros((len(d), 4))
    for f in range(folds):
        m = League(quick).fit(d[fold != f])
        out[fold == f] = m.predict(d[fold == f])
    return out
