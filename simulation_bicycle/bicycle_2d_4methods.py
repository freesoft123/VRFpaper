# -*- coding: utf-8 -*-
"""四种方法共用文献[11] simplified bicycle 运动学的二维对比仿真。"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bicycle_2d as B
from bicycle_2d import (Bicycle, crosses, force_proposed, force_ref8,
                        force_ref12, rect_geom, hex_geom, R_SAFE)
from sopc_apf import DEFAULT, dist_point_segments
from ref9_method import DEFAULT9

DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)
GAPS = (3, 5, 8, 10)
MAX_STEPS = 3000
STEP = 0.1

# ---- 文献[11] dit 版本参数（pathplanner.py main6 / FDAPF）----
ROBOT_SIZE = 0.1
LOOKAHEAD = 4.0
K_REP = (1.0, 4.0)
K_ATTR = (0.2, 1.0)
K_DIST = (2.0, 4.0)
K_INER = (0.0, 1.0)
T_INERTIA = 1.0
LM_VRANGE = 2.0
LM_TURNING = 2 * np.pi
LM_TIME = 6.0
LM_PREC = 0.1


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _angle_diff(a1, a2):
    return _wrap(a2 - a1)


def ref11_repulsive(pos, obs, k_rep, k_dist, heading):
    d = pos - obs
    r = np.linalg.norm(d, axis=1)
    eff = r - ROBOT_SIZE
    m = (eff > 0) & (r < k_dist + ROBOT_SIZE)
    rep = np.zeros(2)
    tan = np.zeros(2)
    if np.any(m):
        dm, rm, em = d[m], r[m], eff[m]
        g = (1.0 / em - 1.0 / k_dist)
        nf = k_rep * (g * (1.0 / em) ** 2 * (em / rm))[:, None] * dm
        rep = nf.sum(axis=0)
        cdir = np.array([np.cos(heading), np.sin(heading)])
        cross = cdir[0] * (-dm[:, 1]) - cdir[1] * (-dm[:, 0])
        sgn = np.where(cross >= 0, 1.0, -1.0)
        nt = np.column_stack((-sgn * nf[:, 1], sgn * nf[:, 0]))
        tan = nt.sum(axis=0)
    return rep, tan


def ref11_attractive(pos, goal, k_attr):
    a = k_attr * (goal - pos)
    na = np.linalg.norm(a)
    if na > LOOKAHEAD:
        a = a / na * LOOKAHEAD
    return a


def ref11_inertia(vel_hist, k_inertia, pos, goal):
    if not vel_hist:
        return np.zeros(2)
    inert = np.mean(vel_hist, axis=0) * k_inertia
    dg = np.linalg.norm(goal - pos)
    if dg < LOOKAHEAD:
        inert = inert * (dg / LOOKAHEAD)
    return inert


def detect_lm(pos, hist_pos, hist_head):
    nb = int(LM_TIME / STEP)
    if len(hist_pos) <= nb + 1:
        return False, None
    pos_start = len(hist_pos) - nb - 1
    pos_end = len(hist_pos) - 2
    for i in range(pos_start, pos_end):
        if np.linalg.norm(pos - hist_pos[i]) < LM_PREC and i < pos_end / 2:
            return True, hist_pos[i]
    mean_pose = np.mean(hist_pos[pos_start + 1:pos_end + 1], axis=0)
    sumt = 0.0
    for i in range(pos_start, pos_end):
        sumt += abs(_angle_diff(hist_head[i], hist_head[i + 1]))
    if np.linalg.norm(pos - mean_pose) < LM_VRANGE and sumt > LM_TURNING:
        return True, mean_pose
    return False, None


def update_coeffs(state, in_lm, pos, goal):
    dt = STEP
    if in_lm:
        state["k_rep"] = min(state["k_rep"] * (1 + 0.5 * dt), K_REP[1])
        state["k_attr"] = max(state["k_attr"] * (1 - 0.1 * dt), K_ATTR[0])
        state["k_inertia"] = max(state["k_inertia"] * (1 - 0.02 * dt), K_INER[0])
        state["k_dist"] = min(state["k_dist"] * (1 + 0.1 * dt), K_DIST[1])
    else:
        state["k_rep"] = max(state["k_rep"] * (1 - 0.5 * dt), K_REP[0])
        state["k_attr"] = min(state["k_attr"] * (1 + 0.5 * dt), K_ATTR[1])
        state["k_inertia"] = min(state["k_inertia"] * (1 + 0.02 * dt), K_INER[1])
        state["k_dist"] = max(state["k_dist"] * (1 - 1.0 * dt), K_DIST[0])
    dg = np.linalg.norm(goal - pos)
    if dg < state["k_dist"]:
        state["k_rep"] *= (dg / state["k_dist"]) ** 2


def simulate(start, method, walls, obs, g1, g2, mid, goal):
    rob = Bicycle(start, L=0.1)
    path = [rob.pos.copy()]
    min_clear = np.inf
    hit = None
    step_time = 0.0
    lam = 0.8

    st = {}
    if method == "ref8":
        st = {"vgoal": None, "restricted": []}
    elif method == "ref12":
        st = {"wp": None}
    elif method == "ref11":
        st = dict(k_rep=K_REP[0], k_attr=K_ATTR[1], k_inertia=0.5,
                  k_dist=K_DIST[0])
    cfg8 = dict(DEFAULT, Rp=4.0, rs=0.5, recompute_vgoal=True,
                fr2_dir="-target", att_target="current", ra_target="real")
    cfg12 = dict(DEFAULT9)
    virtual = []
    recent_lm = 0.0
    hist_pos = [rob.pos.copy()]
    hist_head = []
    vel_hist = []

    for k in range(MAX_STEPS):
        t0 = time.perf_counter()
        if method == "prop":
            if k and k % 50 == 0:
                if np.linalg.norm(rob.pos - path[-51]) < 0.1 and lam > 0.3:
                    lam = max(0.3, lam - 0.1)
            F = force_proposed(rob.pos, obs, lam)
        elif method == "ref8":
            F = force_ref8(rob.pos, goal, obs, cfg8, st)
        elif method == "ref12":
            F = force_ref12(rob.pos, goal, obs, cfg12, st)
        else:
            if recent_lm < STEP:
                flag, vpos = detect_lm(rob.pos, hist_pos, hist_head)
                if flag:
                    recent_lm = 2.0
                    if vpos is not None:
                        virtual.append(np.array(vpos, float))
            else:
                recent_lm -= STEP
            update_coeffs(st, STEP < recent_lm <= 2.0, rob.pos, goal)
            obs_all = np.vstack([obs, np.array(virtual)]) if virtual else obs
            rep, tan = ref11_repulsive(rob.pos, obs_all, st["k_rep"],
                                       st["k_dist"], rob.theta)
            attr = ref11_attractive(rob.pos, goal, st["k_attr"])
            inert = ref11_inertia(vel_hist, st["k_inertia"], rob.pos, goal)
            F = attr + rep + tan + inert
        rob.step(F)
        step_time += time.perf_counter() - t0

        prev = path[-1]
        new = rob.pos.copy()
        min_clear = min(min_clear, dist_point_segments(new, walls))
        h = crosses(prev, new, g1, g2)
        path.append(new)
        if method == "ref11":
            hist_pos.append(new.copy())
            hist_head.append(rob.theta)
            vel_hist.append(new - prev)
            if len(vel_hist) > int(T_INERTIA / STEP):
                vel_hist.pop(0)
        if h is not None:
            hit = h
            break

    dev = None if hit is None else float(np.linalg.norm(hit - mid))
    return dict(escaped=hit is not None,
                collision=bool(min_clear < R_SAFE),
                dev=round(dev, 3) if dev is not None else None,
                min_clear=round(float(min_clear), 3),
                steps=int(len(path) - 1),
                step_time=step_time)


def load_starts():
    rect = np.array(json.load(open(os.path.join(DATA, "mc_random100.json")))["starts"], float)
    hx = json.load(open(os.path.join(DATA, "hexagon_results.json")))
    hexs = np.array([x["start"] for x in hx["detail"]["3-paper_adaptive"]], float)
    return rect, hexs


def main():
    rect_starts, hex_starts = load_starts()
    rows = []
    for geo, starts, geom in (("rect", rect_starts, rect_geom),
                              ("hex", hex_starts, hex_geom)):
        for gap in GAPS:
            walls, obs, g1, g2, mid, goal = geom(gap)
            for mk, lab in (("prop", "本文方法"), ("ref8", "文献[8]方法"),
                            ("ref11", "文献[11]方法"), ("ref12", "文献[12]方法")):
                t0 = time.time()
                res = [simulate(s, mk, walls, obs, g1, g2, mid, goal) for s in starts]
                safe = [r for r in res if r["escaped"] and not r["collision"]]
                devs = [r["dev"] for r in safe if r["dev"] is not None]
                steps = sum(r["steps"] for r in res)
                stime = sum(r["step_time"] for r in res)
                rows.append(dict(
                    geo=geo, gap=gap, method=lab,
                    n=len(res), n_safe=len(safe),
                    n_collision=sum(r["collision"] for r in res),
                    mean_dev=round(float(np.mean(devs)), 3) if devs else None,
                    mean_steps=round(float(np.mean([r["steps"] for r in safe])), 1) if safe else None,
                    per_step_ms=round(1000.0 * stime / max(steps, 1), 4),
                ))
                r = rows[-1]
                print("%s gap=%2d %-10s 成功 %3d 碰撞 %3d 偏差 %s 步数 %s 单步 %.4f ms (%.0fs)" % (
                    geo, gap, lab, r["n_safe"], r["n_collision"], r["mean_dev"],
                    r["mean_steps"], r["per_step_ms"], time.time() - t0), flush=True)
    json.dump(dict(rows=rows), open(os.path.join(OUT, "bicycle_2d_4methods.json"), "w"),
              ensure_ascii=False, indent=1)
    print("written", os.path.join(OUT, "bicycle_2d_4methods.json"))


if __name__ == "__main__":
    main()
