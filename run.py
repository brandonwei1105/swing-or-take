"""Usage:
  python run.py demo                    run everything on simulated data (check your setup first)
  python run.py fetch                   download Statcast (default 2024 2025 2026)
  python run.py build                   train, validate and write the site files
  Options: --seasons 2025 2026   --quick (faster, rougher)
"""
import argparse
import numpy as np
from swingdecision.config import OUT, WEB
from swingdecision.data import count_values, prepare, swing_take_values
from swingdecision.export import export
from swingdecision.fetch import fetch, hitter_names, load_raw
from swingdecision.hitters import HitterEffects
from swingdecision.models import League, cross_predict, swing_rate
from swingdecision.validate import leaderboard, report, shipped


def pipeline(raw, seasons, names=None, truth=None, quick=False, web=WEB):
    simulated = truth is not None
    d = prepare(raw)
    last = max(seasons)
    train, test = d[d["game_year"] < last], d[d["game_year"] == last]
    if train.empty or test.empty:
        raise SystemExit("Needs at least two seasons: earlier ones to train, the latest to test")
    print(f"{len(d):,} usable pitches; train {len(train):,}, test {len(test):,}")

    print("1/3 Training and validating on the latest season ...")
    W = count_values(raw[raw["game_year"] < last])
    model = League(quick).fit(train)
    eff = HitterEffects().fit(train, cross_predict(train, quick))
    lp = model.predict(test)
    ap = eff.adjust(test, lp)
    text, metrics = report(train, test, W, lp, ap)
    if simulated:
        extra, m2 = truth_check(test, W, ap, lp, truth)
        text += extra
        metrics |= m2
    print("2/3 Refitting on all data ...")
    W = count_values(raw)
    oof = cross_predict(d, quick)
    model = League(quick).fit(d)
    eff = HitterEffects().fit(d, oof)
    new = (d["game_year"] == last).to_numpy()
    board = leaderboard(d[new], oof[new], swing_rate(d, quick)[new], W)
    more, _ = shipped(d[new], eff.adjust(d[new], oof[new]))
    text += more
    OUT.mkdir(exist_ok=True)
    head = "# Validation report" + (" (simulated data, not real baseball findings)" if simulated else "")
    (OUT / "report.md").write_text(f"{head}\n\nTrain: {min(seasons)}-{last - 1}. Test: {last}.\n\n{text}\n", encoding="utf-8")
    if names is None:
        try:
            names = hitter_names(board["batter"])
        except Exception as e:
            print("Could not look up hitter names, using IDs instead:", e)
            names = {}
    board.assign(name=board["batter"].map(names)).to_csv(OUT / "leaderboard.csv", index=False, encoding="utf-8-sig")

    print("3/3 Writing the site files ...")
    export(d, model, eff, W, board, names, simulated, seasons, web)
    print(f"Done. Report: {OUT / 'report.md'}  Site: {web}")
    return metrics


def truth_check(test, W, ap, lp, T):
    P = T.probs(test["batter"].to_numpy(), test["cell"].to_numpy(), test["x_away"].to_numpy(), test["z_norm"].to_numpy(),
                test["balls"].to_numpy(), test["strikes"].to_numpy(), test["pt"].to_numpy(), test["same_hand"].to_numpy())
    edge = lambda p: np.subtract(*swing_take_values(W, test["balls"], test["strikes"], *p.T))
    t, a, l = edge(P), edge(ap), edge(lp)
    clear = np.abs(t) > .015
    m = dict(agree=float(((t > 0) == (a > 0)).mean()), agree_clear=float(((t > 0) == (a > 0))[clear].mean()),
             corr=float(np.corrcoef(t, a)[0, 1]), mae_adj=float(np.abs(t - a).mean()), mae_league=float(np.abs(t - l).mean()))
    return (f"\n\n## 5. Against the known truth of the simulation\n- Same verdict: {m['agree']:.1%}; leaving out pitches within 0.015 runs: {m['agree_clear']:.1%}"
            f"\n- Correlation of the swing-minus-take edge: {m['corr']:.3f}"
            f"\n- Mean error: league model {m['mae_league']:.4f} runs, with hitter adjustments {m['mae_adj']:.4f} runs\n"), m


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("cmd", choices=["demo", "fetch", "build"])
    a.add_argument("--seasons", type=int, nargs="+", default=[2024, 2025, 2026])
    a.add_argument("--quick", action="store_true")
    o = a.parse_args()
    if o.cmd == "fetch":
        fetch(o.seasons)
    elif o.cmd == "build":
        pipeline(load_raw(o.seasons), o.seasons, quick=o.quick)
    else:
        from swingdecision.simulate import simulate
        raw, T, names = simulate(seasons=tuple(o.seasons))
        pipeline(raw, o.seasons, names, T, o.quick)
