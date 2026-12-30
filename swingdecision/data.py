"""Clean the data, build features and value each count."""
import numpy as np
import pandas as pd
from .config import *

FEATURES = ["x_away", "z_norm", "balls", "strikes", "same_hand", "lefty_bat",
            "velo", "brk_x", "brk_z"] + [f"pt_{p}" for p in PITCH_TYPES]


def add_features(d):
    """d needs x_away, z_norm, balls, strikes, stand, p_throws, pt, velo, brk_x, brk_z."""
    d["same_hand"] = (d["stand"] == d["p_throws"]).astype("int8")
    d["lefty_bat"] = (d["stand"] == "L").astype("int8")
    for p in PITCH_TYPES:
        d[f"pt_{p}"] = (d["pt"] == p).astype("int8")
    d["cell"] = d["pt"].map(PITCH_GROUP).astype(int) * 2 + in_zone(d["x_away"], d["z_norm"])
    return d


def in_zone(x, z):
    return ((np.abs(x) <= ZONE_HALF) & (z >= 0) & (z <= 1)).astype(int)


def to_mid_plate(d):
    """How far each pitch still moves (feet, x and z) from the front to the middle of the plate.

    Savant measures plate_x / plate_z at the front of the plate through 2025 and at the middle from
    2026. The slope at the plate is approximated from velocity, movement and a typical release point.
    """
    dist, half = 54.0, 8.5 / 12
    t = dist / (d["release_speed"].astype(float) * 1.467 * 0.955)
    rel_x = np.where(d["p_throws"] == "R", -1.9, 1.9)
    sx = (d["plate_x"].astype(float) - rel_x + d["pfx_x"].astype(float)) / dist
    sz = (d["plate_z"].astype(float) - 5.8 + d["pfx_z"].astype(float) - 16.1 * t ** 2) / dist
    return sx * half, sz * half


def one_zone(d):
    """Put every season on the 2026 ABS zone.

    Before 2026 the zone was set per pitch from the hitter's stance; from 2026 it is a share of his
    height. Pitch location also moved from the front to the middle of the plate. Mixing the two
    shifts the scale between seasons. Heights come from each hitter's
    2026 zone; hitters not seen in 2026 get a height predicted from their old zone.
    """
    new = d["game_year"] >= ABS_FROM
    if not new.any():
        return d
    dx, dz = to_mid_plate(d)
    d["plate_x"] = d["plate_x"].astype(float) + dx.where(~new, 0)
    d["plate_z"] = d["plate_z"].astype(float) + dz.where(~new, 0)
    top, bot = d["sz_top"].astype(float), d["sz_bot"].astype(float)
    height = (top[new] / ABS_TOP).groupby(d.loc[new, "batter"]).median()
    if (~new).any():
        old = pd.DataFrame({"b": d.loc[~new, "batter"], "t": top[~new], "o": bot[~new]}).groupby("b")[["t", "o"]].mean()
        both = old.index.intersection(height.index)
        if len(both) >= 10:
            X = lambda t: np.column_stack([np.ones(len(t)), t["t"], t["o"]])
            coef = np.linalg.lstsq(X(old.loc[both]), height[both].to_numpy(), rcond=None)[0]
            rest = old.index.difference(height.index)
            height = pd.concat([height, pd.Series(X(old.loc[rest]) @ coef, index=rest)])
    h = d["batter"].map(height)
    d["sz_top"], d["sz_bot"] = (h * ABS_TOP).fillna(top), (h * ABS_BOT).fillna(bot)
    return d


def prepare(raw):
    d = raw.copy()
    d["pt"] = d["pitch_type"].map(PITCH_MAP)
    need = ["pt", "plate_x", "plate_z", "sz_top", "sz_bot", "release_speed", "pfx_x", "pfx_z"]
    d = d.dropna(subset=need)
    d = d[(d["balls"] <= 3) & (d["strikes"] <= 2) & (d["sz_top"] - d["sz_bot"] > 0.8)].copy()
    d = one_zone(d)
    # Mirror left-handed hitters so positive always means away.
    # plate_x is from the catcher's view; right-handed hitters stand on the negative side.
    side = np.where(d["stand"] == "R", 1.0, -1.0)
    d["x_away"] = d["plate_x"].astype(float) * side
    d["brk_x"] = d["pfx_x"].astype(float) * side
    d["brk_z"] = d["pfx_z"].astype(float)
    d["z_norm"] = ((d["plate_z"] - d["sz_bot"]) / (d["sz_top"] - d["sz_bot"])).astype(float)
    d["velo"] = d["release_speed"].astype(float)
    d["balls"], d["strikes"] = d["balls"].astype(int), d["strikes"].astype(int)

    desc = d["description"]
    d["kind"] = np.select(
        [desc.isin(WHIFF), desc.isin(FOUL), desc.isin(IN_PLAY), desc.isin(CALLED), desc.isin(BALL)],
        ["whiff", "foul", "inplay", "called", "ball"], default="other")
    # Bunts, pitchouts, hit batters and automatic balls/strikes are not ordinary swing/take choices.
    bunt = d["events"].fillna("").str.contains("bunt")
    d = d[(d["kind"] != "other") & ~bunt].copy()
    d["swing"] = d["kind"].isin(["whiff", "foul", "inplay"]).astype(int)
    d["xw"] = d["estimated_woba_using_speedangle"].astype(float).fillna(d["woba_value"].astype(float))
    return add_features(d).reset_index(drop=True)


def count_values(raw):
    """W[b, s]: mean final wOBA of plate appearances that passed through a b-s count."""
    r = raw.dropna(subset=["events"])
    r = r[(r["woba_denom"] == 1) & (r["events"] != "intent_walk")].copy()
    r["final"] = r["estimated_woba_using_speedangle"].astype(float).fillna(r["woba_value"].astype(float))
    # Strikeouts and walks have no contact quality, so use woba_value
    no_contact = r["events"].isin(["strikeout", "strikeout_double_play", "walk", "hit_by_pitch"])
    r.loc[no_contact, "final"] = r.loc[no_contact, "woba_value"].astype(float)
    key = ["game_pk", "at_bat_number"]
    seen = raw[key + ["balls", "strikes"]].drop_duplicates()
    m = seen.merge(r[key + ["final"]].dropna(), on=key)
    m = m[(m["balls"] <= 3) & (m["strikes"] <= 2)]
    t = m.groupby(["balls", "strikes"])["final"].mean()
    if len(t) != 12:
        raise ValueError("Too little data: some counts never occur")
    return np.array([[t[(b, s)] for s in range(3)] for b in range(4)])


def swing_take_values(W, b, s, p_cs, p_whiff, p_foul, xw):
    """Return (swing value, take value) in runs, relative to the count before the pitch.

    p_whiff + p_foul + p_inplay = 1; p_cs is the chance of a called strike if taken.
    """
    b, s = np.asarray(b), np.asarray(s)
    now = W[b, s]
    after_ball = np.where(b == 3, WALK_WOBA, W[np.minimum(b + 1, 3), s])
    after_strike = np.where(s == 2, 0.0, W[b, np.minimum(s + 1, 2)])
    after_foul = np.where(s == 2, now, after_strike)
    take = p_cs * after_strike + (1 - p_cs) * after_ball - now
    swing = p_whiff * after_strike + p_foul * after_foul + (1 - p_whiff - p_foul) * xw - now
    return swing / WOBA_SCALE, take / WOBA_SCALE


def realized_value(W, d):
    """What each pitch was actually worth, for validating the model."""
    k = d["kind"].to_numpy()
    f = lambda name: (k == name).astype(float)
    sw, tk = swing_take_values(W, d["balls"], d["strikes"], f("called"), f("whiff"), f("foul"),
                               d["xw"].fillna(0).to_numpy())
    return np.where(d["swing"] == 1, sw, tk)
