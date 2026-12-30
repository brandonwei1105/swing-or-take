"""Hitter adjustments by empirical Bayes shrinkage.

Start from the league model and see which way each hitter's residuals lean. Hitters with few
pitches are pulled back toward zero. Two levels: the hitter overall, then hitter x 6 cells
(fastball / breaking / offspeed x in / out of the zone).
"""
import numpy as np
import pandas as pd

CELLS = 6


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _sig(x):
    return 1 / (1 + np.exp(-x))


def _shrink(key, resid, info):
    """One-step random intercept: delta = S / (I + 1/tau^2), with tau^2 from the method of moments."""
    g = pd.DataFrame({"k": key, "S": resid, "I": info}).groupby("k").sum()
    tau2 = max((g["S"] ** 2 - g["I"]).sum() / (g["I"] ** 2).sum(), 1e-6)
    return (g["S"] / (g["I"] + 1 / tau2)), tau2


class HitterEffects:
    def fit(self, d, pred):
        self.whiff, self.power, self.tau = {}, {}, {}
        swing = (d["swing"] == 1).to_numpy()
        con = (d["kind"] == "inplay").to_numpy() & d["xw"].notna().to_numpy()
        bat, cell = d["batter"].to_numpy(), d["cell"].to_numpy()

        # Whiffs, on the logit scale
        b, c, y, p = bat[swing], cell[swing], (d["kind"] == "whiff").to_numpy()[swing], pred[swing, 1]
        main, self.tau["whiff"] = _shrink(b, y - p, p * (1 - p))
        p2 = _sig(_logit(p) + main.reindex(b).to_numpy())
        sub, self.tau["whiff_cell"] = _shrink(b * 10 + c, y - p2, p2 * (1 - p2))
        self.whiff = (main, sub)

        # Contact quality, on the xwOBA scale
        b, c = bat[con], cell[con]
        r = d["xw"].to_numpy(float)[con] - pred[con, 3]
        v = r.var()
        main, self.tau["power"] = _shrink(b, r / v, np.full(len(r), 1 / v))
        r2 = r - main.reindex(b).to_numpy()
        sub, self.tau["power_cell"] = _shrink(b * 10 + c, r2 / v, np.full(len(r), 1 / v))
        self.power = (main, sub)
        return self

    def offsets(self, batter, cell):
        batter, cell = np.asarray(batter), np.asarray(cell)
        def get(pair):
            return (pair[0].reindex(batter).fillna(0).to_numpy()
                    + pair[1].reindex(batter * 10 + cell).fillna(0).to_numpy())
        return get(self.whiff), get(self.power)

    def adjust(self, d, pred):
        return apply_offsets(pred, *self.offsets(d["batter"], d["cell"]))


def apply_offsets(pred, dw, dp):
    out = pred.copy()
    out[:, 1] = _sig(_logit(pred[:, 1]) + dw)
    # Given contact, keep the league model's split between foul and in play
    out[:, 2] = pred[:, 2] * (1 - out[:, 1]) / np.clip(1 - pred[:, 1], 1e-6, None)
    out[:, 3] = np.clip(pred[:, 3] + dp, 0.02, 1.2)
    return out
