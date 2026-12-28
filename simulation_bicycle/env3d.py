# -*- coding: utf-8 -*-
"""3D U-shaped enclosure (open box) + the three methods, generalised to 3D.

Geometry: cuboid x in [0,Lx], y in [0,Ly], z in [0,Lz]; five faces closed,
the x = Lx face carries a wall panel over z in [0, Lz-gap], leaving an opening
of height `gap` at the top (z in [Lz-gap, Lz]) - the 3D analogue of the 2D gap.
"""

import numpy as np

Lx, Ly, Lz = 20.0, 10.0, 10.0
GOAL = np.array([22.0, 5.0, 25.0])
SPACING = 0.5


def sample_rect(origin, u, v, du, dv, spacing):
    pts = []
    nu = max(int(round(du / spacing)), 1)
    nv = max(int(round(dv / spacing)), 1)
    for i in range(nu + 1):
        for j in range(nv + 1):
            pts.append(origin + u * (du * i / nu) + v * (dv * j / nv))
    return pts


def build(gap):
    """Return (wall segments as rectangles, obstacle points)."""
    rects = [
        (np.array([0.0, 0.0, 0.0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), Ly, Lz),   # x=0
        (np.array([0.0, 0.0, 0.0]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), Lx, Lz),   # y=0
        (np.array([0.0, Ly, 0.0]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), Lx, Lz),    # y=Ly
        (np.array([0.0, 0.0, 0.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), Lx, Ly),   # z=0
        (np.array([0.0, 0.0, Lz]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), Lx, Ly),    # z=Lz
    ]
    if gap < Lz:
        rects.append((np.array([Lx, 0.0, 0.0]), np.array([0, 1.0, 0]),
                      np.array([0, 0, 1.0]), Ly, Lz - gap))                                  # x=Lx 局部隔墙
    pts = []
    for o, u, v, du, dv in rects:
        pts.extend(sample_rect(o, u, v, du, dv, SPACING))
    pts = np.array(pts)
    return rects, pts


def wall_distance(p, rects):
    best = np.inf
    for o, u, v, du, dv in rects:
        rel = p - o
        a = float(np.dot(rel, u))
        b = float(np.dot(rel, v))
        n = np.cross(u, v)
        n = n / np.linalg.norm(n)
        dn = abs(float(np.dot(rel, n)))
        da = max(0.0, -a, a - du)
        db = max(0.0, -b, b - dv)
        best = min(best, float(np.sqrt(dn ** 2 + da ** 2 + db ** 2)))
    return best


def opening_bounds(gap):
    """(z_min, z_max, y_min, y_max) of the opening on the x=Lx face."""
    return Lz - gap, Lz, 0.0, Ly


def opening_center(gap):
    return np.array([Ly / 2.0, Lz - gap / 2.0])


def sample_starts(n, rng, margin=0.5):
    return rng.uniform([margin, margin, margin],
                       [Lx - margin, Ly - margin, Lz - margin], size=(n, 3))
