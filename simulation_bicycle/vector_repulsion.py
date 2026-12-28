# -*- coding: utf-8 -*-
"""稿件《基于向量计算的路径规划算法研究》本文方法的实现。

按 docx 中 OMML 公式（2.2 节算法步骤 1-8 与 2.3.1 改进式）：
  V_xi = P_oi - P_cur                    障碍物点指向机器人的向量
  r_xi = |V_xi|
  基础：F_repi = V_xi / r_xi^2             (二维)
  改进：F_repi = V_xi / (r_xi * (r_xi - lam * r_min))   (二维, lam 为调节系数)
  F_rep = sum_i F_repi ; F = F_rep / |F_rep|            (归一化, 保留方向)
  U 型封闭区内 F_att = 0
  S_q = L * F ; P_next = P_cur + S_q
"""

import numpy as np


def step(pos, obs, cfg):
    d = pos - obs                       # V_xi = P_oi - P_cur（每个障碍物点）
    r = np.linalg.norm(d, axis=1)
    r = np.maximum(r, 1e-9)
    lam = cfg["lam_rep"]
    if lam <= 0.0:
        F = (d / r[:, None] ** 2).sum(axis=0)
    else:
        rmin = r.min()
        denom = r * np.maximum(r - lam * rmin, 1e-3)
        F = (d / denom[:, None]).sum(axis=0)
    n = np.linalg.norm(F)
    return F / n if n > 1e-12 else np.zeros(2)


def simulate(start, obs, cfg, segs=None, stop_x=None, max_steps=3000):
    pos = np.array(start, float)
    path = [pos.copy()]
    status = "max_steps"
    cross_y = None
    min_clear = np.inf
    for k in range(max_steps):
        d = step(pos, obs, cfg)
        if not np.any(d):
            status = "stalled"
            break
        new = pos + cfg["L"] * d
        if segs is not None:
            from sopc_apf import dist_point_segments
            min_clear = min(min_clear, dist_point_segments(new, segs))
        if stop_x is not None and pos[0] < stop_x <= new[0]:
            t = (stop_x - pos[0]) / max(new[0] - pos[0], 1e-12)
            cross_y = float(pos[1] + t * (new[1] - pos[1]))
            path.append(new.copy())
            status = "crossed"
            break
        pos = new
        path.append(pos.copy())
    return dict(path=np.array(path), status=status, steps=len(path) - 1,
                cross_y=cross_y, min_clear=float(min_clear))
