# -*- coding: utf-8 -*-
"""把论文方法放到"任意三角形封闭区 + 一边开口"中做仿真。

几何：不等边三角形 A(0,0)、B(20,0)、C(4,14)，开口取在边 B–C 的中点处。
起始点：三角形内部距三边均不小于 0.5 m 的 100 个随机点（种子 20261007）。
评价标准与论文 3.2 节一致：成功穿越、碰撞次数、穿越开口平均偏差、平均步数。
对比方法：文献[7]方法（原文参数）、文献[11]方法。
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sopc_apf import DEFAULT, dist_point_segments, simulate as sopc_simulate
from ref9_method import DEFAULT9, simulate as r9_simulate
from vector_repulsion import simulate as vr_simulate

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

A, B, C = np.array([0.0, 0.0]), np.array([20.0, 0.0]), np.array([4.0, 14.0])
EDGES = [(A, B), (B, C), (C, A)]
OPEN_EDGE = 1                     # 开口开在 B–C 边上
SPACING = 0.5                     # 障碍物点间距，与论文一致
GAP_LIST = (3, 5, 8, 10)
N_START = 100
R_SAFE = 0.5
MAX_STEPS = 2000
VR = dict(L=0.1, lam_rep=0.6)     # 论文方法：λ=0.6
REF7 = dict(DEFAULT, Rp=4.0, rs=0.5, recompute_vgoal=True,
            fr2_dir="-target", att_target="current", ra_target="real")


def sample_segment(p, q, skip=()):
    """沿线段按 SPACING 取点；skip 为要跳过的参数区间列表。"""
    length = float(np.linalg.norm(q - p))
    n = max(int(np.floor(length / SPACING)), 1)
    pts = []
    for k in range(n + 1):
        t = k / n
        if any(lo <= t <= hi for lo, hi in skip):
            continue
        pts.append(p + t * (q - p))
    return pts


def build(gap):
    """返回 (墙段列表, 障碍物点, 开口端点, 开口中心, 外法向, 目标点)。"""
    p, q = EDGES[OPEN_EDGE]
    e = (q - p) / np.linalg.norm(q - p)
    mid = 0.5 * (p + q)
    half = gap / 2.0
    g1, g2 = mid - half * e, mid + half * e
    t1 = half / np.linalg.norm(q - p)
    skip = [(0.5 - t1, 0.5 + t1)]

    walls, obs = [], []
    for i, (u, v) in enumerate(EDGES):
        if i == OPEN_EDGE:
            # 该边被开口分成两段墙体，开口本身不计入墙体
            walls.extend([(u, g1), (g2, v)])
            obs.extend(sample_segment(u, v, skip))
        else:
            walls.append((u, v))
            obs.extend(sample_segment(u, v))
    obs = np.array(obs)

    # 外法向：背离三角形内部（内部点取三个顶点的形心）
    n = np.array([-e[1], e[0]])
    centroid = (A + B + C) / 3.0
    if np.dot(mid + n - centroid, n) < 0:
        n = -n
    goal = mid + 6.0 * n
    return walls, obs, g1, g2, mid, n, goal


def sample_starts(seed=20261007):
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < N_START:
        cand = np.array([rng.uniform(0, 20), rng.uniform(0, 14)])
        # 三角形内部（用重心坐标判断）
        v0, v1, v2 = B - A, C - A, cand - A
        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
        d20, d21 = v2 @ v0, v2 @ v1
        den = d00 * d11 - d01 * d01
        u = (d11 * d20 - d01 * d21) / den
        v = (d00 * d21 - d01 * d20) / den
        if u < 0 or v < 0 or u + v > 1:
            continue
        if min(dist_point_segments(cand, EDGES) for _ in [0]) < R_SAFE:
            continue
        pts.append(cand)
    return pts


def first_crossing(path, g1, g2):
    """路径首次穿过开口线段的点与步数。"""
    d = g2 - g1
    for i in range(1, len(path)):
        s0 = np.cross(d, path[i - 1] - g1)
        s1 = np.cross(d, path[i] - g1)
        if s0 == 0 or s1 == 0 or s0 * s1 < 0:
            seg = path[i] - path[i - 1]
            denom = np.cross(seg, d)
            if abs(denom) < 1e-12:
                continue
            tt = np.cross(g1 - path[i - 1], d) / denom      # 沿路径的参数
            ss = np.cross(g1 - path[i - 1], seg) / denom    # 沿开口的参数
            if 0.0 <= tt <= 1.0 and 0.0 <= ss <= 1.0:
                return path[i - 1] + tt * seg, i
    return None, None


def evaluate(start, method, walls, obs, g1, g2, mid, goal):
    if method == "paper":
        path = vr_simulate(start, obs, VR, segs=None,
                           max_steps=MAX_STEPS)["path"]
    elif method == "ref7":
        path = sopc_simulate(start, goal, obs, REF7, method="sopc",
                             segs=None)["path"]
    else:
        path = r9_simulate(start, goal, obs, dict(DEFAULT9), sense=1,
                           max_steps=MAX_STEPS)["path"]
    hit, k = first_crossing(path, g1, g2)
    used = path[:k + 1] if hit is not None else path
    clear = float(min(dist_point_segments(p, walls) for p in used))
    return dict(
        escaped=bool(hit is not None),
        dev=None if hit is None else round(float(np.linalg.norm(hit - mid)), 3),
        collision=bool(clear < R_SAFE),
        min_clear=round(clear, 3),
        steps=int(k if hit is not None else len(path) - 1),
        path=[(round(float(x), 3), round(float(y), 3)) for x, y in used],
    )


def main():
    starts = sample_starts()
    json.dump([[float(p[0]), float(p[1])] for p in starts],
              open(os.path.join(OUT, "triangle_starts.json"), "w"))
    methods = [("本文方法（λ=0.6）", "paper"),
               ("文献[7]方法（原文参数）", "ref7"),
               ("文献[11]方法", "ref11")]
    rows, detail = [], {}
    for gap in GAP_LIST:
        walls, obs, g1, g2, mid, n, goal = build(gap)
        for name, key in methods:
            res = [evaluate(s, key, walls, obs, g1, g2, mid, goal) for s in starts]
            ok = [r for r in res if r["escaped"]]
            rows.append(dict(
                gap=gap, method=name, n=len(res), n_escape=len(ok),
                rate=round(100.0 * len(ok) / len(res), 1),
                n_collision=sum(r["collision"] for r in res),
                mean_dev=round(float(np.mean([r["dev"] for r in ok])), 3) if ok else None,
                median_dev=round(float(np.median([r["dev"] for r in ok])), 3) if ok else None,
                max_dev=round(float(np.max([r["dev"] for r in ok])), 3) if ok else None,
                mean_steps=round(float(np.mean([r["steps"] for r in ok])), 1) if ok else None))
            detail["%d-%s" % (gap, key)] = res
            print("gap=%d %s 完成：成功 %d/%d" % (gap, name, len(ok), len(res)),
                  flush=True)
    json.dump(dict(rows=rows, detail=detail,
                   geometry=dict(A=A.tolist(), B=B.tolist(), C=C.tolist(),
                                 open_edge=OPEN_EDGE, spacing=SPACING,
                                 seed=20261007)),
              open(os.path.join(OUT, "triangle_results.json"), "w"))
    print("结果已写入 outputs/triangle_results.json")


if __name__ == "__main__":
    main()
