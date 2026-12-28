# -*- coding: utf-8 -*-
"""任意多边形封闭区 + 一条边开口：本文方法（停滞检测自适应 λ）与对比方法。

多边形：不规则凸四边形、五边形、凹多边形（L 形）各一个；
开口取在各自的最长边上，宽度 3/5/8/10 m；
起始点：多边形内部距各边均不小于 0.5 m 的 100 个随机点（种子 20261008）；
评价指标与论文 3.2 节一致。
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sopc_apf import DEFAULT, dist_point_segments, simulate as sopc_simulate
from ref9_method import DEFAULT9, simulate as r9_simulate
import triangle_experiment as T
import triangle_adaptive_lambda as A

OUT = T.OUT
FIG = T.FIG
SPACING = 0.5
GAP_LIST = (3, 5, 8, 10)
N_START = 100
R_SAFE = 0.5
MAX_STEPS = 2000
VR = dict(L=0.1, lam_rep=0.6)
REF7 = dict(DEFAULT, Rp=4.0, rs=0.5, recompute_vgoal=True,
            fr2_dir="-target", att_target="current", ra_target="real")
STAG = dict(lam0=0.6, lam_min=0.3, window=100, move_tol=0.1, step_down=0.1)

POLYGONS = {
    "凸四边形": [(0, 0), (18, 0), (21, 8), (5, 15)],
    "五边形": [(0, 3), (12, 0), (22, 5), (17, 14), (4, 12)],
    "凹多边形(L形)": [(0, 0), (20, 0), (20, 7), (9, 7), (9, 15), (0, 15)],
}


def ccw(poly):
    poly = [np.array(p, float) for p in poly]
    s = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, poly[1:] + poly[:1]))
    return poly if s > 0 else poly[::-1]


def inside(p, poly):
    x, y = p
    c = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xin:
                c = not c
    return c


def edges_of(poly):
    return [(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))]


def sample_segment(p, q, skip=()):
    n = max(int(np.floor(float(np.linalg.norm(q - p)) / SPACING)), 1)
    out = []
    for k in range(n + 1):
        t = k / n
        if any(lo <= t <= hi for lo, hi in skip):
            continue
        out.append(p + t * (q - p))
    return out


def build(poly, open_idx, gap):
    p, q = poly[open_idx], poly[(open_idx + 1) % len(poly)]
    e = (q - p) / np.linalg.norm(q - p)
    mid = 0.5 * (p + q)
    g1, g2 = mid - gap / 2.0 * e, mid + gap / 2.0 * e
    t1 = (gap / 2.0) / np.linalg.norm(q - p)
    skip = [(0.5 - t1, 0.5 + t1)]
    walls, obs = [], []
    for i, (u, v) in enumerate(edges_of(poly)):
        if i == open_idx:
            walls.extend([(u, g1), (g2, v)])
            obs.extend(sample_segment(u, v, skip))
        else:
            walls.append((u, v))
            obs.extend(sample_segment(u, v))
    n = np.array([e[1], -e[0]])          # 逆时针多边形的外法向
    goal = mid + 6.0 * n
    return walls, np.array(obs), g1, g2, mid, n, goal


def sample_starts(poly, seed=20261008):
    rng = np.random.default_rng(seed)
    ed = edges_of(poly)
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    out = []
    while len(out) < N_START:
        c = np.array([rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys))])
        if not inside(c, poly):
            continue
        if dist_point_segments(c, ed) < R_SAFE:
            continue
        out.append(c)
    return out


def evaluate(start, method, walls, obs, g1, g2, mid, goal):
    if method == "paper_fixed":
        path = T.vr_simulate(start, obs, VR, segs=None, max_steps=MAX_STEPS)["path"]
        hit, k = T.first_crossing(path, g1, g2)
    elif method == "paper_adaptive":
        path, hit, k = A.simulate_stagnation(start, obs, g1, g2, **STAG)
    elif method == "ref7":
        path = sopc_simulate(start, goal, obs, REF7, method="sopc", segs=None)["path"]
        hit, k = T.first_crossing(path, g1, g2)
    else:
        path = r9_simulate(start, goal, obs, dict(DEFAULT9), sense=1,
                           max_steps=MAX_STEPS)["path"]
        hit, k = T.first_crossing(path, g1, g2)
    used = path if hit is None else path[:k + 1]
    clear = float(min(dist_point_segments(p, walls) for p in used))
    return dict(escaped=bool(hit is not None),
                dev=None if hit is None else round(float(np.linalg.norm(hit - mid)), 3),
                collision=bool(clear < R_SAFE),
                min_clear=round(clear, 3),
                steps=int(k if hit is not None else len(path) - 1))


METHODS = [("本文方法（自适应λ，停滞检测）", "paper_adaptive"),
           ("本文方法（固定λ=0.6）", "paper_fixed"),
           ("文献[7]方法（原文参数）", "ref7"),
           ("文献[11]方法", "ref11")]


def main():
    rows, detail = [], {}
    for name, verts in POLYGONS.items():
        poly = ccw(verts)
        lengths = [float(np.linalg.norm(b - a)) for a, b in edges_of(poly)]
        open_idx = int(np.argmax(lengths))
        starts = sample_starts(poly)
        print("%s：最长边 %.2f m（第 %d 条），起始点 %d 个"
              % (name, lengths[open_idx], open_idx, len(starts)), flush=True)
        for gap in GAP_LIST:
            walls, obs, g1, g2, mid, n, goal = build(poly, open_idx, gap)
            for label, key in METHODS:
                res = [evaluate(s, key, walls, obs, g1, g2, mid, goal) for s in starts]
                ok = [r for r in res if r["escaped"]]
                rows.append(dict(
                    poly=name, gap=gap, method=label, n=len(res),
                    n_escape=len(ok), rate=round(100.0 * len(ok) / len(res), 1),
                    n_collision=sum(r["collision"] for r in res),
                    mean_dev=round(float(np.mean([r["dev"] for r in ok])), 3) if ok else None,
                    mean_steps=round(float(np.mean([r["steps"] for r in ok])), 1) if ok else None))
                detail["%s-%d-%s" % (name, gap, key)] = [
                    dict(start=[round(float(s[0]), 3), round(float(s[1]), 3)], **r)
                    for s, r in zip(starts, res)]
                print("   gap=%d %s 成功 %d/100" % (gap, label, len(ok)), flush=True)
    json.dump(dict(rows=rows, detail=detail,
                   polygons={k: [list(map(float, p)) for p in v] for k, v in POLYGONS.items()}),
              open(os.path.join(OUT, "polygon_results.json"), "w"),
              ensure_ascii=False)
    print("已写入 outputs/polygon_results.json")


if __name__ == "__main__":
    main()
