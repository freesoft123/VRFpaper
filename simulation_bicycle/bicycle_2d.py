# -*- coding: utf-8 -*-
"""二维自行车运动学仿真：三种方法共用同一套"简化自行车"运动学。

运动学模型取自论文文献[11]（Kilic et al.）的 BabyRobot（pathplanner.py）：
  状态 pos/theta(航向)/v/psi(速度方向)/wheel_angle(转向角)；
  约束 speed_max/min、acc_max/brake_max、wheel_angle_max、wheel_acc_max；
  更新  v += acc_engine*dt（限幅）；psi += (v/L)*tan(delta)*dt；pos += v*[cos psi, sin psi]*dt。
合力 F 作为期望加速度方向 a = F/|F| 输入。

参数（本实验）：机器人尺寸 L = 0.1 m（轮距）、dt = 0.1 s、speed_max = 1.0 m/s、
speed_min = -1.0、acc_max = brake_max = 1.0、wheel_angle_max = pi/4、wheel_acc_max = 2pi；
碰撞：机器人中心到墙面的最小距离 < 0.5 m 视为碰撞。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sopc_apf import (DEFAULT, u_enclosure, dist_point_segments,
                      collision_prediction, set_virtual_goal, repulsive_force)
from ref9_method import repulsion_sum, gap_waypoint, DEFAULT9
import polygon_experiment as P

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
GAPS = (3, 5, 8, 10)
N_START = 100
R_SAFE = 0.5
MAX_STEPS = 3000

# ---------------- 简化自行车运动学 ----------------
def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Bicycle:
    def __init__(self, pos, L=0.1, dt=0.1, speed_max=1.0, speed_min=-1.0,
                 acc_max=1.0, brake_max=1.0, wheel_angle_max=np.pi / 4,
                 wheel_acc_max=2 * np.pi, theta=0.0):
        self.pos = np.array(pos, float)
        self.L = L
        self.dt = dt
        self.theta = theta          # 车体航向
        self.v = 0.0                # 速度标量
        self.psi = theta            # 速度方向
        self.wheel_angle = 0.0
        self.wheel_desired = 0.0
        self.wheel_acc = 0.0
        self.acc_engine = 0.0
        self.speed_max, self.speed_min = speed_max, speed_min
        self.acc_max, self.brake_max = acc_max, brake_max
        self.wheel_angle_max, self.wheel_acc_max = wheel_angle_max, wheel_acc_max

    def step(self, F):
        # 输入合力 F，按简化自行车模型更新速度、前轮转角、航向和位置
        n = np.linalg.norm(F)                  # 合力幅值
        if n < 1e-12:                          # 合力近似为零
            self.acc_engine = 0.0              # 不施加驱动/制动加速度
            return                             # 保持当前速度、转向角和位置不变
        a = F / n                              # 单位期望加速度方向
        th_d = np.arctan2(a[1], a[0])          # 由合力方向得到期望航向角
        turn = _wrap(th_d - self.theta)        # 期望航向与当前航向的夹角，归一化到 [-π, π]
        if self.v < 0:                         # 若机器人当前处于倒车状态
            turn = -turn                       # 倒车时转向符号取反
        engine_push = n                        # 以合力幅值作为期望驱动加速度（文献[11] feed_kinematic）
        if abs(turn) > np.pi / 2:              # 期望方向位于车体后方
            engine_push = -engine_push         # 目标在车后方 → 改为倒车
        self.wheel_desired = float(np.clip(turn, -self.wheel_angle_max, self.wheel_angle_max))
        # 期望前轮转角等于航向误差，并限制在最大转向角以内
        need = _wrap(self.wheel_desired - self.wheel_angle) / self.dt
        # 由当前前轮转角到期望前轮转角所需的转向角速度
        self.wheel_acc = float(np.clip(need, -self.wheel_acc_max, self.wheel_acc_max))
        # 对转向角速度做最大转向加速度限幅
        self.wheel_angle = float(np.clip(self.wheel_angle + self.wheel_acc * self.dt,
                                         -self.wheel_angle_max, self.wheel_angle_max))
        # 按转向角速度积分更新前轮转角，并再次做最大转角限幅
        self.acc_engine = float(np.clip(engine_push, -self.brake_max, self.acc_max))
        # 对驱动/制动加速度做限幅
        self.v = float(np.clip(self.v + self.acc_engine * self.dt, self.speed_min, self.speed_max))
        # 对速度积分更新，并限制在最小/最大速度之间
        self.psi = _wrap(self.psi + (self.v / self.L) * np.tan(self.wheel_angle) * self.dt)
        # 简化自行车模型：速度方向角按 v/L·tan(δ) 更新
        self.theta = self.psi                  # 简化模型下车体航向与速度方向一致
        self.pos = self.pos + self.v * np.array([np.cos(self.psi), np.sin(self.psi)]) * self.dt
        # 沿速度方向积分，更新机器人位置


def crosses(p, q, g1, g2):
    d = g2 - g1
    s0 = np.cross(d, p - g1)
    s1 = np.cross(d, q - g1)
    if s0 == 0 or s1 == 0 or s0 * s1 < 0:
        seg = q - p
        denom = np.cross(seg, d)
        if abs(denom) < 1e-12:
            return None
        tt = np.cross(g1 - p, d) / denom
        ss = np.cross(g1 - p, seg) / denom
        if 0.0 <= tt <= 1.0 and 0.0 <= ss <= 1.0:
            return p + tt * seg
    return None


# ---------------- 三种方法的逐步力 ----------------
def force_proposed(pos, obs, lam):
    d = pos - obs
    r = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
    rmin = r.min()
    return (d / (r * np.maximum(r - lam * rmin, 1e-3))[:, None]).sum(axis=0)


def force_ref8(pos, goal, obs, cfg, st):
    if cfg["recompute_vgoal"] or st["vgoal"] is None:
        nr = collision_prediction(pos, goal, obs, cfg)
        if nr:
            st["vgoal"] = set_virtual_goal(pos, goal, nr, cfg)
            st["restricted"] = nr
        elif cfg["recompute_vgoal"]:
            st["vgoal"] = None
            st["restricted"] = []
    vg = st["vgoal"]
    target = vg if vg is not None else goal
    att_target = goal if cfg["att_target"] == "real" else target
    F = cfg["ks"] * (att_target - pos) + repulsive_force(pos, target, st["restricted"], cfg, goal=goal)
    if vg is not None and np.linalg.norm(pos - vg) <= cfg["L"]:
        st["vgoal"] = None
        st["restricted"] = []
    return F


def force_ref12(pos, goal, obs, cfg, st):
    xa = (goal - pos) / max(np.linalg.norm(goal - pos), 1e-12)
    Fr, n_obs = repulsion_sum(pos, obs, cfg)
    plain = cfg["gamma"] * xa + Fr
    stuck = bool(n_obs > 0) and np.linalg.norm(plain) <= cfg["eps"] * max(np.linalg.norm(Fr), 1.0)
    wp = st.get("wp")
    if wp is not None and np.linalg.norm(pos - wp) <= cfg["wp_radius"]:
        wp = None
        st["wp"] = None
    if wp is None and stuck and cfg["use_waypoint"]:
        wp = gap_waypoint(pos, obs, cfg)
        st["wp"] = wp
    if wp is not None:
        xt = (wp - pos) / max(np.linalg.norm(wp - pos), 1e-12)
        if cfg["vortex"]:
            t = np.deg2rad(90.0)
            Rm = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            F = cfg["gamma"] * xt + Rm @ Fr
        else:
            F = cfg["gamma"] * xt + Fr
    elif stuck and cfg["vortex"]:
        t = np.deg2rad(90.0)
        Rm = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        F = cfg["gamma"] * xa + Rm @ Fr
    else:
        F = plain
    return F


def simulate(start, method, walls, obs, g1, g2, mid, goal):
    rob = Bicycle(start, L=0.1)
    path = [rob.pos.copy()]
    lam = 0.8
    st = {}
    if method == "ref8":
        st = {"vgoal": None, "restricted": []}
    elif method == "ref12":
        st = {"wp": None}
    cfg8 = dict(DEFAULT, Rp=4.0, rs=0.5, recompute_vgoal=True,
                fr2_dir="-target", att_target="current", ra_target="real")
    cfg12 = dict(DEFAULT9)
    min_clear = np.inf
    hit = None
    for k in range(MAX_STEPS):
        if method == "prop":
            if k and k % 50 == 0:
                if np.linalg.norm(rob.pos - path[-51]) < 0.1 and lam > 0.3:
                    lam = max(0.3, lam - 0.1)
            F = force_proposed(rob.pos, obs, lam)
        elif method == "ref8":
            F = force_ref8(rob.pos, goal, obs, cfg8, st)
        else:
            F = force_ref12(rob.pos, goal, obs, cfg12, st)
        rob.step(F)
        prev = path[-1]
        new = rob.pos.copy()
        min_clear = min(min_clear, dist_point_segments(new, walls))
        hit = crosses(prev, new, g1, g2)
        path.append(new)
        if hit is not None:
            break
    dev = None if hit is None else float(np.linalg.norm(hit - mid))
    return dict(escaped=hit is not None, collision=bool(min_clear < R_SAFE),
                dev=round(dev, 3) if dev is not None else None,
                min_clear=round(float(min_clear), 3),
                steps=int(len(path) - 1))


def rect_geom(gap):
    segs, obs = u_enclosure(20.0, 10.0, gap_width=gap, closed_side="near", spacing=0.5)
    obs = np.array(obs, float)
    g1, g2 = np.array([20.0, 10 - gap]), np.array([20.0, 10.0])
    mid = np.array([20.0, 10 - gap / 2.0])
    return segs, obs, g1, g2, mid, np.array([22.0, 25.0])


def hex_geom(gap):
    poly = P.ccw([(0, 0), (16, 0), (23, 6), (17, 14), (5, 15), (-3, 7)])
    L = [float(np.linalg.norm(b - a)) for a, b in P.edges_of(poly)]
    idx = int(np.argmax(L))
    walls, obs, g1, g2, mid, n, goal = P.build(poly, idx, gap)
    return walls, np.array(obs, float), g1, g2, mid, goal


def main():
    rect_starts = []
    rng = np.random.default_rng(20261001)
    for _ in range(N_START):
        rect_starts.append(rng.uniform([0.5, 0.5], [19.5, 9.5]))
    hex_poly = P.ccw([(0, 0), (16, 0), (23, 6), (17, 14), (5, 15), (-3, 7)])
    hex_starts = P.sample_starts(hex_poly)
    rows = []
    for name, starts, geom in (("rect", rect_starts, rect_geom), ("hex", hex_starts, hex_geom)):
        for gap in GAPS:
            walls, obs, g1, g2, mid, goal = geom(gap)
            for mk, lab in (("prop", u"本文方法"), ("ref8", u"文献[8]方法"), ("ref12", u"文献[12]方法")):
                t0 = time.time()
                res = [simulate(s, mk, walls, obs, g1, g2, mid, goal) for s in starts]
                escaped = [r for r in res if r["escaped"]]
                safe = [r for r in escaped if not r["collision"]]
                devs = [r["dev"] for r in safe if r["dev"] is not None]
                rows.append(dict(geo=name, gap=gap, method=lab, n=len(res),
                                 n_escape=len(escaped), n_safe=len(safe),
                                 n_collision=sum(r["collision"] for r in res),
                                 mean_dev=round(float(np.mean(devs)), 3) if devs else None,
                                 mean_steps=round(float(np.mean([r["steps"] for r in safe])), 1) if safe else None))
                print(u"%s gap=%2d %-8s 穿越 %3d 无碰撞成功 %3d 碰撞 %3d 偏差 %s 步数 %s (%.0fs)"
                      % (name, gap, lab, len(escaped), len(safe), rows[-1]["n_collision"],
                         rows[-1]["mean_dev"], rows[-1]["mean_steps"], time.time() - t0), flush=True)
    json.dump(dict(rows=rows), open(os.path.join(OUT, "bicycle_2d_results.json"), "w"),
              ensure_ascii=False, indent=1)
    print(u"已写入 outputs/bicycle_2d_results.json")


if __name__ == "__main__":
    main()
