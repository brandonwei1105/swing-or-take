"""Check the model on the latest season, which it has not seen."""
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from .data import realized_value, swing_take_values


def calibration(y, p, bins=10):
    """Compare predicted and actual rates in 10 bins. Returns the table and the weighted mean gap."""
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    t = pd.DataFrame({"q": q, "p": p, "y": y}).groupby("q").agg(predicted=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
    return t, float((t["n"] * (t["predicted"] - t["actual"]).abs()).sum() / t["n"].sum())


def report(train, test, W, league_pred, adj_pred):
    L = []
    add = lambda s="": L.append(s)
    metrics = {}

    tk = (test["swing"] == 0).to_numpy()
    y, p = (test["kind"] == "called").to_numpy()[tk].astype(int), league_pred[tk, 0]
    _, ece = calibration(y, p)
    metrics["cs_auc"], metrics["cs_ece"] = roc_auc_score(y, p), ece
    add("## 1. Called strike if taken")
    add(f"- AUC: {metrics['cs_auc']:.3f}")
    add(f"- Calibration error: {ece:.3%} (mean gap between predicted and actual rates; lower is better)")

    sw = ~tk
    y3 = test["kind"].map({"whiff": 0, "foul": 1, "inplay": 2}).to_numpy()[sw].astype(int)
    def three(P):
        a = P[sw]
        return np.column_stack([a[:, 1], a[:, 2], 1 - a[:, 1] - a[:, 2]])
    # Baseline: average rates by count only
    ts = train[train["swing"] == 1]
    base = pd.crosstab([ts["balls"], ts["strikes"]], ts["kind"], normalize="index")[["whiff", "foul", "inplay"]]
    bp = base.loc[list(zip(test["balls"][sw], test["strikes"][sw]))].to_numpy()
    ll = [log_loss(y3, q, labels=[0, 1, 2]) for q in (bp, three(league_pred), three(adj_pred))]
    metrics["ll_base"], metrics["ll_league"], metrics["ll_adj"] = ll
    _, ece = calibration((y3 == 0).astype(int), adj_pred[sw, 1])
    metrics["whiff_ece"] = ece
    add("\n## 2. Swing outcome (whiff / foul / in play), log loss, lower is better")
    add(f"- Count-only baseline: {ll[0]:.4f}\n- League model: {ll[1]:.4f}\n- With hitter adjustments: {ll[2]:.4f}")
    add(f"- Whiff calibration error: {ece:.3%}")

    c = (test["kind"] == "inplay").to_numpy() & test["xw"].notna().to_numpy()
    t = test["xw"].to_numpy(float)[c]
    mean = train.loc[train["kind"] == "inplay", "xw"].mean()
    rm = [float(np.sqrt(np.mean((t - q) ** 2))) for q in (np.full(len(t), mean), league_pred[c, 3], adj_pred[c, 3])]
    metrics["rmse_base"], metrics["rmse_league"], metrics["rmse_adj"] = rm
    add("\n## 3. xwOBA on balls in play, RMSE, lower is better")
    add(f"- Always guess the mean: {rm[0]:.4f}\n- League model: {rm[1]:.4f}\n- With hitter adjustments: {rm[2]:.4f}")
    add("- A single batted ball is mostly luck, so gains here are small by nature.")

    vs, vt = swing_take_values(W, test["balls"], test["strikes"], *adj_pred.T)
    real = realized_value(W, test)
    add("\n## 4. Decision value, predicted vs actual (runs per pitch)")
    add("| Predicted edge of swinging | Swings: predicted | Swings: actual | Takes: predicted | Takes: actual | Swing rate |\n|---|---|---|---|---|---|")
    edge = vs - vt
    q = pd.qcut(edge, 6, labels=False)
    gap = []
    for i in range(6):
        g = q == i
        a, b = g & sw, g & tk
        f = lambda m, v: f"{v[m].mean():+.3f}" if m.sum() > 50 else "n/a"
        gap += [abs(vs[a].mean() - real[a].mean())] if a.sum() > 50 else []
        gap += [abs(vt[b].mean() - real[b].mean())] if b.sum() > 50 else []
        add(f"| {edge[g].mean():+.3f} | {f(a, vs)} | {f(a, real)} | {f(b, vt)} | {f(b, real)} | {sw[g].mean():.0%} |")
    metrics["value_gap"] = float(np.mean(gap))
    add(f"\nMean gap between predicted and actual across groups: {metrics['value_gap']:.4f} runs.")
    return "\n".join(L), metrics


def shipped(d, pred):
    """Calibration of the final model on the latest season, each game predicted by a model that never saw it."""
    s = (d["swing"] == 1).to_numpy()
    k = d["kind"].to_numpy()
    out = {}
    for name, y, p in [("Called strike", k[~s] == "called", pred[~s, 0]), ("Whiff", k[s] == "whiff", pred[s, 1])]:
        out[name] = calibration(y.astype(int), p)[1]
    text = "\n\n## Final model, latest season (cross-fitted)\n" + "\n".join(f"- {n} calibration error: {e:.3%}" for n, e in out.items())
    return text, out


def leaderboard(d, league_pred, swing_prob, W, min_pitches=500):
    """Decision runs above average per 100 pitches; higher is better.

    Each choice is compared with what a league-average hitter would do with the same pitch. Values
    come from the league model, not the hitter's own: with his own values, sluggers are punished
    because every pitch is worth more to them.
    """
    vs, vt = swing_take_values(W, d["balls"], d["strikes"], *league_pred.T)
    e = vs - vt
    gain = (d["swing"].to_numpy() - swing_prob) * e * 100
    t = pd.DataFrame({"batter": d["batter"], "n": 1, "lay_off": np.where(e < 0, gain, 0.0), "attack": np.where(e > 0, gain, 0.0)})
    g = t.groupby("batter").sum()
    g = g[g["n"] >= min_pitches]
    g["lay_off"], g["attack"] = g["lay_off"] / g["n"], g["attack"] / g["n"]
    g["added"] = g["lay_off"] + g["attack"]
    return g.sort_values("added", ascending=False).reset_index()
