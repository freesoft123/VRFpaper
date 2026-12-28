# -*- coding: utf-8 -*-
"""
文献[5]逃逸方法（SOPC-APF）在《基于向量计算的路径规划算法研究》U 型封闭区中的复现。

文献[5]：李二超, 王玉华. 改进人工势场法的移动机器人避障轨迹研究[J].
          计算机工程与应用, 2022, 58(6): 296-304. doi:10.3778/j.issn.1002-8331.2108-0122

复现的公式（原文编号）：
  (9)  U_rep(q) = 0.5*a*[(1/||q-q_obs||) - 1/rho_o]^2 * R_A^N ,  ||q-q_obs|| <= rho_o ; 0 otherwise
       R_A = 机器人与目标点之间的欧氏距离, N = 0.5
  (10) F_rep(q) = a*F_R1(q) + a*M*F_R2(q) ,  ||q-q_obs|| <= rho_o
  (11) F_R1 = [(1/||q-q_obs||) - 1/rho_o] * R_A^M / ||q-q_obs||^3
       F_R2 = -[(1/||q-q_obs||) - 1/rho_o]^2 * R_A^M / 2
  算法1：预测碰撞 -> 精简受限障碍物 -> 每次旋转 3° 求偏转角 gamma -> 设置虚拟目标点
  算法2：对受限障碍物按 M 分段（rho_o/2 内外）计算斥力分量并求和
"""

import numpy as np


def sample_segment(p0, p1, spacing):
    p0 = np.array(p0, float)
    p1 = np.array(p1, float)
    n = max(int(np.ceil(np.linalg.norm(p1 - p0) / spacing)), 1)
    return [p0 + (p1 - p0) * (i / n) for i in range(n + 1)]


def u_enclosure(length=20.0, width=10.0, gap_width=None, closed_side="far", spacing=0.5):
    """
    稿件中的 U 型封闭区：长方形，长 = length（沿 x），宽 = width（沿 y），
    缺口开在 +x 方向的"宽"边上；gap_width=None 表示整条边敞开（完全敞口）。
    gap_width 小于 width 时，该边由一段隔墙封住，隔墙贴 closed_side 所在的一端。
    """
    segs = [
        [(0.0, 0.0), (length, 0.0)],
        [(0.0, width), (length, width)],
        [(0.0, 0.0), (0.0, width)],
    ]
    if gap_width is not None and gap_width < width:
        wall_len = width - gap_width
        if closed_side == "far":
            segs.append([(length, width), (length, width - wall_len)])
        else:
            segs.append([(length, 0.0), (length, wall_len)])

    obs = []
    for a, b in segs:
        obs.extend(sample_segment(a, b, spacing))
    uniq = []
    for p in obs:
        if not any(np.allclose(p, q, atol=1e-9) for q in uniq):
            uniq.append(p)
    return segs, np.array(uniq)


def dist_point_segments(p, segs):
    best = np.inf
    for a, b in segs:
        a = np.array(a, float)
        b = np.array(b, float)
        ab = b - a
        t = 0.0 if np.dot(ab, ab) == 0 else np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0)
        best = min(best, np.linalg.norm(p - (a + t * ab)))
    return best


def dist_point_line(p, a, b):
    ab = b - a
    n = np.linalg.norm(ab)
    if n == 0:
        return np.linalg.norm(p - a)
    return abs(ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0])) / n


DEFAULT = dict(
    ks=15.0,
    alpha=1.1,
    M=2.0,
    M_inner=0.5,
    rho_o=2.5,
    Rp=4.0,
    rs=0.5,
    L=0.1,
    R=0.5,
    goal_tol=0.2,
    max_steps=3000,
    rot_step_deg=3.0,
    fr2_dir="-target",         # F_R2 指向："target"=指向当前（虚拟）目标, "-target"=背向
    att_target="current",      # 引力指向："real"=始终指向真实目标点, "current"=指向当前目标
    recompute_vgoal=True,      # 虚拟目标点是否每步重算（False 表示保持到抵达再重算）
    ra_target="real",          # R_A 取值："current"=到当前目标, "real"=到真实目标
)


def traditional_apf_step(pos, goal, obs, cfg):
    F = cfg["ks"] * (goal - pos)
    for o in obs:
        r = np.linalg.norm(pos - o)
        if r <= 1e-9:
            r = 1e-9
        if r <= cfg["rho_o"]:
            mag = cfg["alpha"] * (1.0 / r - 1.0 / cfg["rho_o"]) / r ** 2
            F = F + mag * (pos - o) / r
    return F


def collision_prediction(pos, goal, obs, cfg):
    """向量化的算法1前半部分：在预测距离内、且落在机器人-目标连线安全带内的障碍物。"""
    d = obs - pos
    r0 = np.linalg.norm(d, axis=1)
    mask = r0 <= cfg["Rp"]
    if not np.any(mask):
        return []
    ab = goal - pos
    n = np.linalg.norm(ab)
    if n < 1e-12:
        return []
    dist_line = np.abs(ab[0] * d[:, 1] - ab[1] * d[:, 0]) / n
    mask &= dist_line <= cfg["rs"]
    idx = np.where(mask)[0]
    return [(obs[i], float(r0[i])) for i in idx]


def deflection_angle(pos, goal, restricted, cfg):
    u_goal = goal - pos
    u_goal = u_goal / max(np.linalg.norm(u_goal), 1e-12)

    signed = 0.0
    for o, r0 in restricted:
        u = (o - pos) / max(r0, 1e-12)
        signed += u_goal[0] * u[1] - u_goal[1] * u[0]
    sign = -1.0 if signed >= 0 else 1.0

    step = np.deg2rad(cfg["rot_step_deg"])
    k = 1
    while k <= int(round(np.pi / step)):
        ang = sign * k * step
        c, s = np.cos(ang), np.sin(ang)
        d = np.array([u_goal[0] * c - u_goal[1] * s, u_goal[0] * s + u_goal[1] * c])
        p2 = pos + d * max(np.linalg.norm(goal - pos), 1e-9)
        if all(dist_point_line(o, pos, p2) > cfg["rs"] for o, _ in restricted):
            return ang
        k += 1
    return sign * np.pi / 2


def sopc_step(pos, goal, obs, cfg):
    """按原文图 2 流程的单步：虚拟目标点一旦设定就保持，抵达后再重算。"""
    raise NotImplementedError


def set_virtual_goal(pos, goal, restricted, cfg):
    gamma = deflection_angle(pos, goal, restricted, cfg)
    rmax = max(r0 for _, r0 in restricted)
    base = np.arctan2(goal[1] - pos[1], goal[0] - pos[0])
    ang = base + gamma
    return pos + rmax * np.array([np.cos(ang), np.sin(ang)])


def repulsive_force(pos, target, restricted, cfg, goal=None):
    """算法2：对受限障碍物按 M 分段求和。"""
    if not restricted:
        return np.zeros(2)
    ra_ref = target if cfg["ra_target"] == "current" else (goal if goal is not None else target)
    O = np.array([o for o, _ in restricted])
    r = np.array([r0 for _, r0 in restricted])
    keep = r <= cfg["rho_o"]
    if not np.any(keep):
        return np.zeros(2)
    O, r = O[keep], np.maximum(r[keep], 1e-9)
    R_A = max(float(np.linalg.norm(ra_ref - pos)), 1e-9)
    M = np.where(r > cfg["rho_o"] / 2.0, cfg["M"], cfg["M_inner"])
    base = 1.0 / r - 1.0 / cfg["rho_o"]
    FR1 = base * R_A ** M / r ** 3
    FR2 = (base ** 2) * R_A ** M / 2.0
    u_away = (pos - O) / r[:, None]
    u_tgt = (target - pos) / max(np.linalg.norm(target - pos), 1e-12)
    u2 = u_tgt if cfg["fr2_dir"] == "target" else -u_tgt
    F = (cfg["alpha"] * FR1)[:, None] * u_away + (cfg["alpha"] * M * FR2)[:, None] * u2
    return F.sum(axis=0)


def simulate(start, goal, obs, cfg, method="sopc", segs=None):
    pos = np.array(start, float)
    goal = np.array(goal, float)
    path = [pos.copy()]
    virtuals = []
    status = "max_steps"
    min_clear = dist_point_segments(pos, segs) if segs is not None else np.inf

    vgoal = None
    restricted = []
    for _ in range(cfg["max_steps"]):
        if method == "sopc":
            if cfg["recompute_vgoal"] or vgoal is None:
                new_restricted = collision_prediction(pos, goal, obs, cfg)
                if new_restricted:
                    vgoal = set_virtual_goal(pos, goal, new_restricted, cfg)
                    restricted = new_restricted
                    virtuals.append(vgoal.copy())
                elif cfg["recompute_vgoal"]:
                    vgoal = None
                    restricted = []
            target = vgoal if vgoal is not None else goal
            att_target = goal if cfg["att_target"] == "real" else target
            F = cfg["ks"] * (att_target - pos) + repulsive_force(
                pos, target, restricted, cfg, goal=goal)
        else:
            F = traditional_apf_step(pos, goal, obs, cfg)

        n = np.linalg.norm(F)
        if n < 1e-12:
            status = "local_minimum"
            break
        pos = pos + cfg["L"] * F / n
        path.append(pos.copy())

        if segs is not None:
            min_clear = min(min_clear, dist_point_segments(pos, segs))

        if np.linalg.norm(pos - goal) <= cfg["goal_tol"]:
            status = "success"
            break
        if vgoal is not None and np.linalg.norm(pos - vgoal) <= cfg["L"]:
            vgoal = None
            restricted = []

    return dict(path=np.array(path), status=status, steps=len(path) - 1,
                min_clear=min_clear, virtuals=virtuals)
