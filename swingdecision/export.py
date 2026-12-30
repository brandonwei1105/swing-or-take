"""Pack the model into small files. The site needs no Python; it does the math in the browser."""
import base64
import json
import numpy as np
import pandas as pd
from .config import *
from .data import add_features

GX = np.linspace(-1.7, 1.7, 17)
GZ = np.linspace(-0.6, 1.6, 17)


def _smooth(a):
    """Tree models have stepped edges; smooth lightly with [1 2 1]."""
    for ax in (0, 1):
        p = np.pad(a, [(1, 1) if i == ax else (0, 0) for i in range(2)], mode="edge")
        n = a.shape[ax]
        t = lambda o: np.take(p, range(o, o + n), axis=ax)
        a = (t(0) + 2 * t(1) + t(2)) / 4
    return a


def export(d, league, hitters, W, board, names, simulated, seasons, out=WEB):
    out.mkdir(exist_ok=True)
    shape = d.groupby(["pt", "p_throws", "stand"])[["velo", "brk_x", "brk_z"]].mean()
    xx, zz = np.meshgrid(GX, GZ)
    grids, shapes = [], {}
    for st in "RL":
        for th in "RL":
            for pt in PITCH_TYPES:
                if (pt, th, st) not in shape.index:
                    continue
                m = shape.loc[(pt, th, st)]
                shapes[f"{pt}{th}{st}"] = [round(float(m.velo), 1), round(float(m.brk_x), 2), round(float(m.brk_z), 2)]
                rows = pd.concat([pd.DataFrame(dict(x_away=xx.ravel(), z_norm=zz.ravel(), balls=b, strikes=s))
                                  for b in range(4) for s in range(3)], ignore_index=True)
                rows = rows.assign(stand=st, p_throws=th, pt=pt, velo=m.velo, brk_x=m.brk_x, brk_z=m.brk_z)
                P = league.predict(add_features(rows)).reshape(12, 17, 17, 4)
                for i in range(12):
                    q = np.stack([_smooth(P[i, :, :, k]) for k in range(4)])
                    raw = np.clip(np.round(q * 255), 0, 255).astype(np.uint8)
                    grids.append({"k": f"{pt}{th}{st}{i // 3}{i % 3}", "g": base64.b64encode(raw.tobytes()).decode()})
    _lines(out / "grids.json", grids)

    top = board.sort_values("n", ascending=False).head(400)["batter"]
    keep = board[board["batter"].isin(top)].reset_index(drop=True)
    stand = d.groupby("batter")["stand"].agg(lambda s: "S" if s.value_counts(normalize=True).min() > .1 and s.nunique() > 1 else s.mode()[0])
    hs = []
    for i, r in keep.iterrows():
        dw, dp = hitters.offsets(np.full(6, r.batter), np.arange(6))
        hs.append(dict(id=int(r.batter), name=names.get(int(r.batter), str(int(r.batter))), stand=stand[r.batter],
                       n=int(r.n), rank=i + 1, loss=round(r.loss, 2), chase=round(r.chase, 2), passive=round(r.passive, 2),
                       w=np.round(dw, 3).tolist(), p=np.round(dp, 3).tolist()))
    _lines(out / "hitters.json", hs)

    # Quiz pool: pitches actually thrown in the latest season, in their natural mix
    pool = d[(d["game_year"] == max(seasons)) & d["batter"].isin(top)
             & d["x_away"].between(-1.6, 1.6) & d["z_norm"].between(-.5, 1.5)]
    qs = pool.sample(min(600, len(pool)), random_state=11)
    _lines(out / "questions.json", [dict(id=int(r.batter), t=r.pt, th=r.p_throws, st=r.stand, b=int(r.balls), s=int(r.strikes),
                                         x=round(r.x_away, 2), z=round(r.z_norm, 2), v=round(r.velo, 1), sw=int(r.swing))
                                    for r in qs.itertuples()])
    (out / "meta.json").write_text(json.dumps(dict(
        simulated=simulated, seasons=list(map(int, seasons)), pitches=len(d), W=np.round(W, 4).tolist(), scale=WOBA_SCALE,
        walk=WALK_WOBA, tossup=TOSS_UP, zone=ZONE_HALF, gx=[GX[0], GX[-1], 17], gz=[GZ[0], GZ[-1], 17], shapes=shapes)))


def _lines(path, rows):
    path.write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows) + "\n]\n", encoding="utf-8")
