"""Simulated data with Savant's columns. The true answer is known, so the algorithm can be checked.

The numbers are set for testing and are not baseball findings.
"""
import numpy as np
import pandas as pd
from .config import PITCH_GROUP, PITCH_TYPES, WALK_WOBA

#        usage  velo  horz. vert. whiff contact
SPEC = {"FF": (.33, 94.3, -.6, 1.35, -.10, .03), "SI": (.16, 93.6, -1.25, .65, -.55, -.01),
        "FC": (.08, 89.5, .2, .65, -.05, -.01), "SL": (.15, 85.8, .4, .15, .40, -.02),
        "ST": (.08, 82.3, 1.15, .1, .40, -.03), "CU": (.08, 79.5, .75, -.8, .35, -.02),
        "CH": (.09, 85.5, -1.2, .5, .35, -.03), "FS": (.03, 86.5, -.9, .25, .55, -.05)}
ARCHETYPES = {1: ("Slugger (sim)", .75, .11), 2: ("Contact hitter (sim)", -.95, -.05),
              3: ("All-around star (sim)", -.45, .08), 4: ("Struggling rookie (sim)", .65, -.05)}


def sig(x):
    return 1 / (1 + np.exp(-x))


def out_dist(x, z):
    """Distance from the edge of the zone in feet; negative inside."""
    dx, dz = np.abs(x) - .83, np.maximum(-z, z - 1) * 1.75
    return np.where((dx > 0) & (dz > 0), np.hypot(dx, dz), np.maximum(dx, dz))


class Truth:
    def __init__(self, n_hitters, rng):
        self.ids = np.arange(1, n_hitters + 1)
        self.w = np.r_[0, rng.normal(0, .35, n_hitters)]
        self.p = np.r_[0, rng.normal(0, .04, n_hitters)]
        for i, (_, w, p) in ARCHETYPES.items():
            self.w[i], self.p[i] = w, p
        self.wc = np.vstack([np.zeros(6), rng.normal(0, .2, (n_hitters, 6))])
        self.eye = np.r_[0, rng.normal(0, .35, n_hitters)]
        self.aggr = np.r_[0, rng.normal(0, .25, n_hitters)]
        self.height = np.r_[6.0, rng.normal(6.05, .2, n_hitters)]
        self.stand = np.concatenate([["R"], rng.choice(["R", "L"], n_hitters, p=[.6, .4])])

    def probs(self, h, cell, x, z, b, s, pt, same):
        o = out_dist(x, z)
        sp = pd.Series(pt).map(lambda k: SPEC[k][4:]).to_list()
        wt, qt = np.array(sp).T
        cs = sig(-(o + .02 - .06 * (b == 3) + .07 * (s == 2)) / .075)
        whiff = sig(-1.75 + wt + 1.9 * np.clip(o + .25, 0, 1.6) + .15 * same + .35 * (z - .5)
                    - .15 * (s == 2) + self.w[h] + self.wc[h, cell])
        foul = (1 - whiff) * np.clip(.47 + .22 * np.clip(o + .2, 0, 1), 0, .8)
        r2 = ((x + .1) / .95) ** 2 + ((z - .52) / .62) ** 2
        xw = np.clip(.22 + .25 * np.exp(-r2 * .8) + qt - .01 * same - .015 * (s == 2) + self.p[h], .03, 1)
        return np.column_stack([cs, whiff, foul, xw])


def simulate(pa_per_season=42000, seasons=(2024, 2025, 2026), n_hitters=320, seed=3):
    rng = np.random.default_rng(seed)
    T = Truth(n_hitters, rng)
    use = rng.gamma(1.2, 1, n_hitters) + .03      # some hitters get few pitches, to test shrinkage
    use[:4] = 3
    parts = []
    for yr in seasons:
        n = pa_per_season
        h = rng.choice(T.ids, n, p=use / use.sum())
        th = rng.choice(["R", "L"], n, p=[.72, .28])
        b, s = np.zeros(n, int), np.zeros(n, int)
        alive = np.arange(n)
        for k in range(1, 25):
            m = len(alive)
            if not m:
                break
            H, bb, ss, TH = h[alive], b[alive], s[alive], th[alive]
            pt = rng.choice(PITCH_TYPES, m, p=np.array([SPEC[q][0] for q in PITCH_TYPES]))
            grp = np.array([PITCH_GROUP[q] for q in pt])
            behind = (bb > ss).astype(float)
            chase = (ss == 2) * .3
            x = rng.normal(.12 + .12 * (grp > 0), .86 - .1 * behind + .12 * chase, m)
            z = rng.normal(.56 - .3 * (grp > 0) - .3 * chase, .5 - .05 * behind, m)
            cell = grp * 2 + ((np.abs(x) <= .83) & (z >= 0) & (z <= 1))
            st = T.stand[H]
            same = (st == TH).astype(int)
            P = T.probs(H, cell, x, z, bb, ss, pt, same)
            o = out_dist(x, z)
            take_more = np.where((bb == 3) & (ss == 0), 2.6, 0) + np.where((bb == 0) & (ss == 0), .75, 0)
            sw = rng.random(m) < sig(.12 - (3.3 + T.eye[H] * 2) * (o + .1) + .85 * (ss == 2) - take_more + T.aggr[H])
            u = rng.random(m)
            whiff, foul = sw & (u < P[:, 1]), sw & (u >= P[:, 1]) & (u < P[:, 1] + P[:, 2])
            play = sw & ~whiff & ~foul
            called = ~sw & (u < P[:, 0])
            ball = ~sw & ~called
            q = rng.beta(P[:, 3] * 1.1, (1 - P[:, 3] * .5) * 2.2 - P[:, 3] * 1.1 + .2)
            xw = np.where(play, q * (P[:, 3] * 1.1 + (1 - P[:, 3] * .5) * 2.2 - P[:, 3] * 1.1 + .2) / 1.1, np.nan)
            strike = whiff | called
            so, bbw = strike & (ss == 2), ball & (bb == 3)
            ev = np.select([play, so, bbw], ["field_out", "strikeout", "walk"], default="")
            val = np.select([play, bbw], [np.nan_to_num(xw), WALK_WOBA], default=0.0)
            v = np.array([SPEC[a][1:4] for a in pt])
            hand, side = np.where(TH == "R", 1, -1), np.where(st == "R", 1, -1)
            top, bot = T.height[H] * .535, T.height[H] * .27      # the zone umpires really call
            old = yr < 2026                                       # older seasons report it differently
            rt = top + old * rng.normal(.19, .08, m)
            rb = bot + old * rng.normal(-.02, .06, m)
            parts.append(pd.DataFrame({
                "game_pk": yr * 10000 + alive // 75, "game_date": f"{yr}-06-01", "game_year": yr, "game_type": "R",
                "at_bat_number": alive % 75, "pitch_number": k, "batter": H, "stand": st, "p_throws": TH,
                "balls": bb, "strikes": ss, "pitch_type": pt, "release_speed": v[:, 0] + rng.normal(0, 1.8, m),
                "pfx_x": (v[:, 1] + rng.normal(0, .25, m)) * hand, "pfx_z": v[:, 2] + rng.normal(0, .25, m),
                "plate_x": x * side, "plate_z": bot + z * (top - bot), "sz_top": rt, "sz_bot": rb,
                "description": np.select([whiff, foul, play, called], ["swinging_strike", "foul", "hit_into_play", "called_strike"], "ball"),
                "events": np.where(ev == "", None, ev), "estimated_woba_using_speedangle": xw,
                "woba_value": np.where(ev == "", np.nan, val), "woba_denom": np.where(ev == "", np.nan, 1.0)}))
            b[alive] += ball & ~bbw
            s[alive] += (strike & ~so) | (foul & (ss < 2))
            alive = alive[ev == ""]
    raw = pd.concat(parts, ignore_index=True)
    from .data import to_mid_plate
    dx, dz = to_mid_plate(raw)
    old = raw["game_year"] < 2026          # older seasons report location at the front of the plate
    raw["plate_x"] -= dx.where(old, 0)
    raw["plate_z"] -= dz.where(old, 0)
    names = {int(i): f"Sim hitter {i:03d}" for i in T.ids} | {k: v[0] for k, v in ARCHETYPES.items()}
    return raw, T, names
