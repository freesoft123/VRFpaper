# -*- coding: utf-8 -*-
"""任意凸多面体封闭区：本文方法（自适应 λ，窗口 50 步）与两种对比方法。

几何：不规则六边形底 + 按 0.65 缩放并平移的顶面，构成凸棱台体（8 个面：2 个六边形 + 6 个梯形侧面）。
开口：取面积最大的侧面，在中点开边长 w 的方形口；墙体按 0.5 m 间距采样为障碍物点。
起始点：多面体内部距各面均不小于 0.5 m 的 100 个随机点。
评价：成功穿越、碰撞次数（路径与面最小距离 < 0.5 m）、穿越开口平均偏差、平均步数。
"""
import json
import os
import time

import numpy as np

from methods3d import ref5_step, ref9_step, unit

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)
GAPS = (3, 5, 8, 10)
N_START = 100
SPACING = 0.5
R_SAFE = 0.5
MAX_STEPS = 1000
SEED = 20261008
BASE = [(0.0, 0.0), (14.0, -1.5), (21.0, 5.0), (17.0, 14.0),
        (5.0, 16.0), (-3.0, 7.0)]
SCALE = 0.65
SHIFT = np.array([1.5, 0.5, 0.0])
HEIGHT = 12.0
VR = dict(L=0.1, formula="new3d", sign=1)
REF7 = dict(L=0.1, ks=15.0, alpha=1.1, M=2.0, M_inner=0.5, rho_o=2.5,
            Rp=4.0, rs=0.5)
REF9 = dict(delta=0.1, p0=1.5, gamma=2.02, eps=0.1, N=200, vortex=True,
            use_waypoint=True, wp_radius=0.3)


class Face(object):
    def __init__(self, verts, centre_of_solid):
        self.v = [np.array(p, float) for p in verts]
        n = np.zeros(3)
        for i in range(len(self.v)):
            a, b = self.v[i], self.v[(i + 1) % len(self.v)]
            n[0] += (a[1] - b[1]) * (a[2] + b[2])
            n[1] += (a[2] - b[2]) * (a[0] + b[0])
            n[2] += (a[0] - b[0]) * (a[1] + b[1])
        n = unit(n)
        if np.dot(n, self.v[0] - centre_of_solid) < 0:
            n = -n
            self.v = self.v[::-1]
        self.n = n
        self.o = self.v[0]
        e1 = self.v[1] - self.v[0]
        self.u = unit(e1)
        self.w = unit(np.cross(self.n, self.u))
        self.centre = np.mean(self.v, axis=0)
        self.area = 0.5 * sum(abs(np.linalg.norm(np.cross(self.v[i] - self.v[0],
                                                        self.v[(i + 1) % len(self.v)] - self.v[0])))
                              for i in range(1, len(self.v) - 1))

    def local(self, p):
        d = np.asarray(p, float) - self.o
        return np.array([np.dot(d, self.u), np.dot(d, self.w), np.dot(d, self.n)])

    def inside_poly(self, uv):
        c = False
        n = len(self.v)
        for i in range(n):
            a = self.local(self.v[i])[:2]
            b = self.local(self.v[(i + 1) % n])[:2]
            if (a[1] > uv[1]) != (b[1] > uv[1]):
                if uv[0] < a[0] + (uv[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
                    c = not c
        return c

    def dist(self, p):
        lp = self.local(p)
        if self.inside_poly(lp[:2]):
            return abs(lp[2])
        best = np.inf
        n = len(self.v)
        for i in range(n):
            a, b = self.v[i], self.v[(i + 1) % n]
            ab = b - a
            t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
            best = min(best, float(np.linalg.norm(p - (a + t * ab))))
        return best

    def dist_hole(self, p, half, c):
        """带方形开口的面：投影落在开口内时，量到开口边缘的距离。"""
        lp = self.local(p)
        if self.inside_poly(lp[:2]):
            du, dv = abs(lp[0] - c[0]), abs(lp[1] - c[1])
            if du <= half and dv <= half:
                rim = min(half - du, half - dv)
                return float(np.hypot(rim, lp[2]))
            return abs(lp[2])
        best = np.inf
        n = len(self.v)
        for i in range(n):
            a, b = self.v[i], self.v[(i + 1) % n]
            ab = b - a
            t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
            best = min(best, float(np.linalg.norm(p - (a + t * ab))))
        return best

    def sample(self, skip_square=None):
        pts = []
        uv = np.array([self.local(v)[:2] for v in self.v])
        lo, hi = uv.min(axis=0), uv.max(axis=0)
        xs = np.arange(lo[0], hi[0] + 1e-9, SPACING)
        ys = np.arange(lo[1], hi[1] + 1e-9, SPACING)
        for x in xs:
            for y in ys:
                if not self.inside_poly(np.array([x, y])):
                    continue
                if skip_square is not None:
                    half, c = skip_square
                    if abs(x - c[0]) <= half and abs(y - c[1]) <= half:
                        continue
                pts.append(self.o + x * self.u + y * self.w)
        return pts


def build_polyhedron():
    c = np.mean(np.array(BASE), axis=0)
    P = [np.array([x, y, 0.0]) for x, y in BASE]
    Q = [np.array([c[0], c[1], 0.0]) + SCALE * (np.array([x, y, 0.0]) - np.array([c[0], c[1], 0.0]))
         + SHIFT + np.array([0, 0, HEIGHT]) for x, y in BASE]
    solid_centre = np.mean(np.array(P + Q), axis=0)
    faces = [Face(P[::-1], solid_centre), Face(Q, solid_centre)]
    for i in range(len(BASE)):
        j = (i + 1) % len(BASE)
        faces.append(Face([P[i], P[j], Q[j], Q[i]], solid_centre))
    return faces


def build_opening(faces, gap):
    side = max(faces[2:], key=lambda f: f.area)
    c = side.local(side.centre)[:2]
    obs = []
    for f in faces:
        obs.extend(f.sample(skip_square=(gap / 2.0, c) if f is side else None))
    goal = side.centre + 6.0 * side.n
    return side, c, np.array(obs), goal


def sample_starts(faces, n=N_START, seed=SEED):
    rng = np.random.default_rng(seed)
    pts = np.array([p for f in faces for p in f.v])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    out = []
    while len(out) < n:
        p = rng.uniform(lo, hi)
        if all(np.dot(f.n, p - f.o) <= -R_SAFE for f in faces):
            out.append(p)
    return out


def clearance(p, faces, side=None, half=None, c=None):
    best = np.inf
    for f in faces:
        if f is side and half is not None:
            best = min(best, f.dist_hole(p, half, c))
        else:
            best = min(best, f.dist(p))
    return best


def cross_opening(prev, cur, side, c, gap):
    d0 = float(np.dot(prev - side.o, side.n))
    d1 = float(np.dot(cur - side.o, side.n))
    if not (d0 < 0 <= d1) or d1 == d0:
        return None
    t = -d0 / (d1 - d0)
    hit = prev + t * (cur - prev)
    uv = side.local(hit)[:2]
    if abs(uv[0] - c[0]) <= gap / 2.0 and abs(uv[1] - c[1]) <= gap / 2.0:
        return hit
    return None


def run_proposed(start, obs, side, c, gap, window=50, lam0=0.6, lam_min=0.3,
                 move_tol=0.1, step_down=0.1, max_steps=MAX_STEPS):
    pos = np.array(start, float)
    path = [pos.copy()]
    lam = lam0
    for k in range(max_steps):
        if k and k % window == 0:
            if np.linalg.norm(pos - path[-window - 1]) < move_tol and lam > lam_min:
                lam = max(lam_min, lam - step_down)
        V = pos - obs
        r = np.maximum(np.linalg.norm(V, axis=1), 1e-9)
        rmin = r.min()
        F = (V / (r * np.maximum(r - lam * rmin, 1e-3) ** 2)[:, None]).sum(axis=0)
        n = np.linalg.norm(F)
        if n < 1e-12:
            break
        pos = pos + VR["L"] * F / n
        hit = cross_opening(path[-1], pos, side, c, gap)
        path.append(pos.copy())
        if hit is not None:
            return np.array(path), hit
    return np.array(path), None


def run_ref(start, goal, obs, side, c, gap, which):
    pos = np.array(start, float)
    path = [pos.copy()]
    state = {"wp": None}
    cfg = REF7 if which == "ref7" else REF9
    step_len = cfg["L"] if which == "ref7" else cfg["delta"]
    for _ in range(MAX_STEPS):
        F = (ref5_step(pos, goal, obs, cfg) if which == "ref7"
             else ref9_step(pos, goal, obs, cfg, state))
        n = np.linalg.norm(F)
        if n < 1e-12:
            break
        pos = pos + step_len * F / n
        hit = cross_opening(path[-1], pos, side, c, gap)
        path.append(pos.copy())
        if hit is not None:
            return np.array(path), hit
    return np.array(path), None


def evaluate(path, hit, faces, side, c, gap):
    used = path if hit is None else path[:int(np.argmin([np.linalg.norm(p - hit) for p in path])) + 1]
    clear = min(clearance(p, faces, side, gap / 2.0, c) for p in used)
    dev = None if hit is None else float(np.linalg.norm(side.local(hit)[:2] - c))
    return dict(escaped=hit is not None, dev=None if dev is None else round(dev, 3),
                collision=bool(clear < R_SAFE), min_clear=round(float(clear), 3),
                steps=len(used) - 1)


def main():
    faces = build_polyhedron()
    starts = sample_starts(faces)
    print(u"多面体：%d 个面，面积 %s，起始点 %d（最小间隙 %.3f）"
          % (len(faces), [round(f.area, 1) for f in faces], len(starts),
             min(clearance(s, faces) for s in starts)), flush=True)
    rows = []
    for gap in GAPS:
        side, c, obs, goal = build_opening(faces, gap)
        print(u"开口 %d m：障碍物点 %d，开口中心 %s" % (gap, len(obs), np.round(side.centre, 2)),
              flush=True)
        for name, key in ((u"本文方法（自适应λ，窗口50步）", u"vr"),
                          (u"文献[7]方法（原文参数）", u"ref7"),
                          (u"文献[11]方法", u"ref11")):
            t0 = time.time()
            res = []
            for s in starts:
                if key == u"vr":
                    path, hit = run_proposed(s, obs, side, c, gap)
                else:
                    path, hit = run_ref(s, goal, obs, side, c, gap, key)
                res.append(evaluate(path, hit, faces, side, c, gap))
            ok = [r for r in res if r["escaped"]]
            devs = [r["dev"] for r in ok if r["dev"] is not None]
            rows.append(dict(gap=gap, method=name, n=len(res), n_escape=len(ok),
                             rate=round(100.0 * len(ok) / len(res), 1),
                             n_collision=sum(r["collision"] for r in res),
                             mean_dev=round(float(np.mean(devs)), 3) if devs else None,
                             median_dev=round(float(np.median(devs)), 3) if devs else None,
                             max_dev=round(float(np.max(devs)), 3) if devs else None,
                             mean_steps=round(float(np.mean([r["steps"] for r in ok])), 1) if ok else None))
            print(u"   %-24s 成功 %3d/100 碰撞 %2d 偏差 %s 步数 %s (%.0fs)"
                  % (name, len(ok), rows[-1]["n_collision"], rows[-1]["mean_dev"],
                     rows[-1]["mean_steps"], time.time() - t0), flush=True)
    json.dump(dict(rows=rows,
                   geometry=dict(base=BASE, scale=SCALE, shift=SHIFT.tolist(), height=HEIGHT),
                   starts=[list(map(float, s)) for s in starts]),
              open(os.path.join(OUT, "polyhedron_results.json"), "w"), ensure_ascii=False)
    print(u"已写入 outputs/polyhedron_results.json")


if __name__ == "__main__":
    main()
