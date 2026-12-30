"""Where does calibration slip? Compares a 2024->2025 test with a 2024-25->2026 test.

Run: python diagnose.py   (uses the data already in data/)
"""
import numpy as np
import pandas as pd
from swingdecision.data import prepare
from swingdecision.fetch import load_raw
from swingdecision.hitters import HitterEffects
from swingdecision.models import League, cross_predict


def bins(y, p, k=10):
    t = pd.DataFrame({"q": pd.qcut(p, k, labels=False, duplicates="drop"), "pred": p, "actual": y})
    g = t.groupby("q").agg(pred=("pred", "mean"), actual=("actual", "mean"), n=("pred", "size"))
    g["gap"] = g["pred"] - g["actual"]
    return g.round(4), float((g["n"] * g["gap"].abs()).sum() / g["n"].sum())


def main(raw):
    d = prepare(raw)
    sw = d["swing"] == 1
    print("== By season ==")
    print(pd.DataFrame({
        "pitches": d.groupby("game_year").size(),
        "zone_top": d.groupby("game_year")["sz_top"].mean(), "zone_bot": d.groupby("game_year")["sz_bot"].mean(),
        "whiff_rate": d[sw].groupby("game_year")["kind"].apply(lambda k: (k == "whiff").mean()),
        "called_rate": d[~sw].groupby("game_year")["kind"].apply(lambda k: (k == "called").mean())}).round(4).to_string())
    years = sorted(d["game_year"].unique())
    for last in years[1:]:
        tr, te = d[d["game_year"] < last], d[d["game_year"] == last]
        lp = League(True).fit(tr).predict(te)
        ap = HitterEffects().fit(tr, cross_predict(tr, True)).adjust(te, lp)
        s = (te["swing"] == 1).to_numpy()
        y = (te["kind"] == "whiff").to_numpy()[s].astype(int)
        c = (te["kind"] == "called").to_numpy()[~s].astype(int)
        print(f"\n== Test on {last} ==")
        for name, a, b in [("Whiff, league model", y, lp[s, 1]), ("Whiff, with hitters", y, ap[s, 1]), ("Called strike", c, lp[~s, 0])]:
            t, e = bins(a, b)
            print(f"{name}: error {e:.4f}, bias {np.mean(b) - np.mean(a):+.4f}")
            if name != "Whiff, league model":
                print(t.to_string())


if __name__ == "__main__":
    main(load_raw([2024, 2025, 2026]))
