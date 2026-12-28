# -*- coding: utf-8 -*-
"""三角形封闭区：λ 随"到开口的距离"自适应减小的对比实验。

调度：机器人离开口较远时用 λ_max，接近开口时线性减小到 λ_min。
同时给出固定 λ=0.6（论文原参数）与固定 λ=0.4 两个基准。
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import triangle_experiment as T
from sopc_apf import dist_point_segments

OUT = T.OUT
MAX_STEPS = T.MAX_STEPS
L_STEP = 0.1


def dist_to_segment(p, a, b):
    ab = b - a
    denom = float(np.dot(ab, ab))
    t = 0.0 if denom == 0 else float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def lam_of(d_open, schedule):
    """schedule: (lam_max, lam_min, d_far, d_near)"""
    lmax, lmin, dfar, dnear = schedule
    if d_open >= dfar:
        return lmax
    if d_open <= dnear:
        return lmin
    w = (dfar - d_open) / (dfar - dnear)
    return lmax - (lmax - lmin) * w


def simulate_adaptive(start, obs, g1, g2, schedule):
    """按距离自适应 λ 的向量斥力规划（算法其余部分与论文一致）。"""
    pos = np.array(start, float)
    path = [pos.copy()]
    for _ in range(MAX_STEPS):
        d_open = dist_to_segment(pos, g1, g2)
        lam = lam_of(d_open, schedule)
        d = pos - obs
        r = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        if lam <= 0.0:
            F = (d / r[:, None] ** 2).sum(axis=0)
        else:
            rmin = r.min()
            F = (d / (r * np.maximum(r - lam * rmin, 1e-3))[:, None]).sum(axis=0)
        n = float(np.linalg.norm(F))
        if n < 1e-12:
            break
        pos = pos + L_STEP * F / n
        path.append(pos.copy())
        hit, k = T.first_crossing(np.array(path[-2:]), g1, g2)
        if hit is not None:
            # 用完整路径再判一次，返回精确穿越点
            hit, k = T.first_crossing(np.array(path), g1, g2)
            return np.array(path), hit, k
    return np.array(path), None, None


def evaluate(start, walls, obs, g1, g2, mid, schedule):
    path, hit, k = simulate_adaptive(start, obs, g1, g2, schedule)
    used = path if hit is None else path[:k + 1]
    clear = float(min(dist_point_segments(p, walls) for p in used))
    return dict(escaped=bool(hit is not None),
                dev=None if hit is None else round(float(np.linalg.norm(hit - mid)), 3),
                collision=bool(clear < T.R_SAFE),
                min_clear=round(clear, 3),
                steps=int(k if hit is not None else len(path) - 1))


SCHEDULES = {
    "固定 λ=0.6（论文参数）": (0.6, 0.6, 0, 0),
    "固定 λ=0.4": (0.4, 0.4, 0, 0),
    "自适应 0.6→0.4，d∈[6,2]": (0.6, 0.4, 6.0, 2.0),
    "自适应 0.6→0.4，d∈[8,4]": (0.6, 0.4, 8.0, 4.0),
    "自适应 0.6→0.3，d∈[8,3]": (0.6, 0.3, 8.0, 3.0),
    "自适应 0.6→0.4，d∈[12,6]": (0.6, 0.4, 12.0, 6.0),
}


def simulate_stagnation(start, obs, g1, g2, lam0=0.6, lam_min=0.3,
                        window=100, move_tol=0.1, step_down=0.1):
    """可实现的自适应：检测到停滞就把 λ 降一档（不需要知道开口位置）。"""
    pos = np.array(start, float)
    path = [pos.copy()]
    lam = lam0
    for k in range(MAX_STEPS):
        if k and k % window == 0:
            moved = float(np.linalg.norm(pos - path[-window - 1]))
            if moved < move_tol and lam > lam_min:
                lam = max(lam_min, lam - step_down)
        d = pos - obs
        r = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        if lam <= 0.0:
            F = (d / r[:, None] ** 2).sum(axis=0)
        else:
            rmin = r.min()
            F = (d / (r * np.maximum(r - lam * rmin, 1e-3))[:, None]).sum(axis=0)
        n = float(np.linalg.norm(F))
        if n < 1e-12:
            break
        pos = pos + L_STEP * F / n
        path.append(pos.copy())
        hit, _ = T.first_crossing(np.array([path[-2], pos]), g1, g2)
        if hit is not None:
            return np.array(path), hit, len(path) - 1
    return np.array(path), None, None


def evaluate_stagnation(start, walls, obs, g1, g2, mid, **kw):
    path, hit, k = simulate_stagnation(start, obs, g1, g2, **kw)
    used = path if hit is None else path[:k + 1]
    clear = float(min(dist_point_segments(p, walls) for p in used))
    return dict(escaped=bool(hit is not None),
                dev=None if hit is None else round(float(np.linalg.norm(hit - mid)), 3),
                collision=bool(clear < T.R_SAFE),
                min_clear=round(clear, 3),
                steps=int(k if hit is not None else len(path) - 1))


def main():
    starts = T.sample_starts()
    rows = []
    for gap in T.GAP_LIST:
        walls, obs, g1, g2, mid, n, goal = T.build(gap)
        for name, sched in SCHEDULES.items():
            res = [evaluate(s, walls, obs, g1, g2, mid, sched) for s in starts]
            ok = [r for r in res if r["escaped"]]
            rows.append(dict(
                gap=gap, method=name, n=len(res), n_escape=len(ok),
                rate=round(100.0 * len(ok) / len(res), 1),
                n_collision=sum(r["collision"] for r in res),
                mean_dev=round(float(np.mean([r["dev"] for r in ok])), 3) if ok else None,
                mean_steps=round(float(np.mean([r["steps"] for r in ok])), 1) if ok else None))
            print("gap=%d %s 成功 %d/100" % (gap, name, len(ok)), flush=True)
    json.dump(rows, open(os.path.join(OUT, "triangle_adaptive_lambda.json"), "w"),
              ensure_ascii=False)
    print("已写入 outputs/triangle_adaptive_lambda.json")


if __name__ == "__main__":
    main()
