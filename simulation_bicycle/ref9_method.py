# -*- coding: utf-8 -*-
"""Reference [9] (Al Jabari et al., IEEE AMC 2022) escape method, full version.

Ingredients reproduced:
  eq (17) scaling : F = gamma * x_a + x_r            (unit-vector fusion)
  eq (18) rotation: F = x_a + R(theta) * sum_i x_r_i  (vortex field, theta = +-90 deg)
  eq (16)/(27)    : local minimum when ||x_a + x_r|| <= eps
  eq (19)-(26)    : N-neighbour gap search -> waypoint in the middle of the widest gap

Runtime policy used here (documented as a reproduction choice):
  * normal mode  : F = gamma*x_a + x_r
  * trap detected: build the gap waypoint once, steer with the vortex field toward it,
                   and once the waypoint radius is reached, aim at the real goal again.
"""

import numpy as np


def rot(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.zeros_like(v)


def repulsion_sum(pos, obs, cfg):
    d = pos - obs
    r = np.linalg.norm(d, axis=1)
    m = r <= cfg["p0"]
    if not np.any(m):
        return np.zeros(2), 0
    return (d[m] / r[m][:, None]).sum(axis=0), int(m.sum())


def gap_waypoint(pos, obs, cfg):
    """eq (19)-(26): take the N nearest points, sort by angle, take the widest gap."""
    d = pos - obs
    r = np.linalg.norm(d, axis=1)
    keep = r > 1e-9
    d, r = d[keep], r[keep]
    if len(r) < 2:
        return None
    idx = np.argsort(r)[: cfg["N"]]
    th = np.arctan2(d[idx, 1], d[idx, 0])
    rk = r[idx]
    order = np.argsort(th)
    th, rk = th[order], rk[order]
    if len(th) < 2:
        return None
    chord = np.sqrt(np.maximum(
        rk[:-1] ** 2 + rk[1:] ** 2 - 2 * rk[:-1] * rk[1:] * np.cos(th[:-1] - th[1:]), 0.0))
    c = int(np.argmax(chord))
    r_star = 0.5 * chord[c]
    a, b = d[idx][order][c], d[idx][order][c + 1]
    mid = 0.5 * (a + b)
    if r_star < 1e-6:
        return None
    return pos + r_star * unit(mid)


def simulate(start, goal, obs, cfg, sense=+1, max_steps=4000):
    pos = np.array(start, float)
    goal = np.array(goal, float)
    path = [pos.copy()]
    waypoints = []
    status = "max_steps"
    wp = None
    for _ in range(max_steps):
        xa = unit(goal - pos)
        Fr, n_obs = repulsion_sum(pos, obs, cfg)
        plain = cfg["gamma"] * xa + Fr
        stuck = (n_obs > 0 and np.linalg.norm(plain) <= cfg["eps"] * max(np.linalg.norm(Fr), 1.0))

        if wp is not None and np.linalg.norm(pos - wp) <= cfg["wp_radius"]:
            wp = None
        if wp is None and stuck and cfg["use_waypoint"]:
            wp = gap_waypoint(pos, obs, cfg)
            if wp is not None:
                waypoints.append(wp.copy())

        if wp is not None:
            xt = unit(wp - pos)
            F = cfg["gamma"] * xt + rot(sense * 90.0) @ Fr if cfg["vortex"] else cfg["gamma"] * xt + Fr
        elif stuck and cfg["vortex"]:
            F = cfg["gamma"] * xa + rot(sense * 90.0) @ Fr
        else:
            F = plain

        n = np.linalg.norm(F)
        if n < 1e-12:
            status = "stalled"
            break
        pos = pos + cfg["delta"] * F / n
        path.append(pos.copy())
        if np.linalg.norm(pos - goal) <= cfg["goal_tol"]:
            status = "success"
            break
    return dict(path=np.array(path), status=status, steps=len(path) - 1,
                waypoints=waypoints)


DEFAULT9 = dict(p0=1.5, gamma=2.02, eps=0.1, delta=0.1, N=200,
                vortex=True, use_waypoint=True, wp_radius=0.3, goal_tol=0.3)
