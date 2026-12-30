import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
from swingdecision.config import WOBA_SCALE
from swingdecision.data import count_values, prepare, swing_take_values
from swingdecision.hitters import _shrink
from swingdecision.simulate import simulate

W = np.array([[.32, .27, .21], [.34, .29, .22], [.39, .33, .25], [.51, .43, .34]])


def val(b, s, cs=0, wh=0, fo=0, xw=0):
    return [float(v) for v in swing_take_values(W, b, s, cs, wh, fo, xw)]


def test_count_transitions():
    assert val(3, 1, cs=0)[1] == pytest.approx((.69 - .43) / WOBA_SCALE)   # walk
    assert val(1, 2, cs=1)[1] == pytest.approx(-.22 / WOBA_SCALE)          # called strikeout
    assert val(1, 2, fo=1)[0] == pytest.approx(0)                          # two-strike foul keeps the count
    assert val(0, 0, fo=1)[0] == pytest.approx((.27 - .32) / WOBA_SCALE)   # foul counts as a strike


def test_shrinkage_pulls_small_samples_harder():
    rng = np.random.default_rng(0)
    key = np.r_[np.repeat(np.arange(200), 200), np.repeat(200, 5)]
    eff = np.r_[rng.normal(0, .5, 200), .5]
    d, _ = _shrink(key, eff[key] + rng.normal(0, 1, len(key)) * 1.0, np.ones(len(key)))
    raw5 = 5 / (5 + 1 / .25)
    assert np.corrcoef(d[:200], eff[:200])[0, 1] > .95
    assert raw5 < .6 and abs(d[200]) < 1


def test_mirroring_and_columns():
    raw, _, _ = simulate(4000, seasons=(2026,), n_hitters=20)
    d = prepare(raw)
    side = np.where(d["stand"] == "R", 1, -1)
    assert np.allclose(d["x_away"], d["plate_x"] * side)
    assert set(d["kind"]) == {"whiff", "foul", "inplay", "called", "ball"}
    w = count_values(raw)
    assert w[3, 0] > w[0, 0] > w[0, 2]


def test_zone_is_consistent_across_seasons():
    raw, T, _ = simulate(6000, seasons=(2025, 2026), n_hitters=40)
    raw = raw[~((raw["game_year"] == 2026) & (raw["batter"] == 5))]      # one hitter without a 2026 zone
    d = prepare(raw)
    true = T.height[d["batter"].to_numpy()] * .535
    old = (d["game_year"] == 2025).to_numpy()
    assert np.abs(raw.loc[raw["game_year"] == 2025, "sz_top"].mean() - true[old].mean()) > .1
    assert np.abs(d["sz_top"].to_numpy() - true).max() < .08
    m = d.groupby("game_year")["z_norm"].mean()
    assert abs(m[2025] - m[2026]) < .02


def test_full_pipeline(tmp_path):
    from run import pipeline
    raw, T, names = simulate(12000, seasons=(2025, 2026), n_hitters=60)
    m = pipeline(raw, [2025, 2026], names, T, quick=True, web=tmp_path)
    assert m["agree_clear"] > .93
    assert m["mae_adj"] < m["mae_league"]
    assert m["ll_adj"] < m["ll_league"] < m["ll_base"]
    assert {f.name for f in tmp_path.iterdir()} == {"grids.json", "hitters.json", "questions.json", "meta.json"}
