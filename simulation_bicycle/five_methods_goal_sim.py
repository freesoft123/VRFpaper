# -*- coding: utf-8 -*-
"""Five-method, five-goal U-enclosure benchmark.

Methods
-------
SOPC-APF : Li and Wang predictive-collision / virtual-target APF
DIT-APF  : Kilic et al. dynamic + tangential + inertial APF
RV-APF   : Al Jabari et al. rotating-vector APF
SA-MAPF  : Liu simulated-annealing MAPF with virtual-target and fuzzy adjustment
VRF-APF  : vector-repulsive-force APF proposed in the manuscript

The experiment uses the same 100 interior starts as the manuscript, four
opening widths (3, 5, 8, and 10 m), and five deterministic exterior goals for
each enclosure. Results are generated for both holonomic and simplified bicycle
kinematics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


APF_DIR = str(Path(__file__).resolve().parent)
if APF_DIR not in sys.path:
    sys.path.insert(0, APF_DIR)

from bicycle_2d import (  # noqa: E402
    Bicycle,
    R_SAFE,
    crosses,
    force_proposed,
    force_ref8,
    force_ref12,
    hex_geom as bicycle_hex_geom,
    rect_geom as bicycle_rect_geom,
)
from bicycle_2d_4methods import (  # noqa: E402
    K_ATTR,
    K_DIST,
    K_INER,
    K_REP,
    STEP,
    T_INERTIA,
    detect_lm,
    ref11_attractive,
    ref11_inertia,
    ref11_repulsive,
    update_coeffs,
)
from ref9_method import DEFAULT9, gap_waypoint  # noqa: E402
from sopc_apf import DEFAULT, dist_point_segments  # noqa: E402


GAPS = (3.0, 5.0, 8.0, 10.0)
N_START = 100
MAX_STEPS = 3000
DT = STEP
V_MAX = 1.0
GOAL_SEED = 20261023
METHODS = ("SOPC-APF", "DIT-APF", "RV-APF", "SA-MAPF", "VRF-APF")
MODELS = ("Holonomic", "Simplified bicycle")

_DATA = {}


class HolonomicRobot:
    """Holonomic velocity kinematic model from Algorithm 2."""

    def __init__(self, pos, dt=DT, speed_max=V_MAX):
        self.pos = np.asarray(pos, float).copy()
        self.dt = float(dt)
        self.speed_max = float(speed_max)
        self.heading = 0.0

    def step(self, force):
        n = float(np.linalg.norm(force))
        if n < 1.0e-12:
            return
        vel = force if n <= self.speed_max else self.speed_max * force / n
        self.pos = self.pos + self.dt * vel
        self.heading = math.atan2(float(vel[1]), float(vel[0]))


def _wrap(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _unit(vector):
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1.0e-12 else np.zeros_like(vector)


def _clearance(point, context):
    """Vectorized minimum distance from a point to all sampled wall segments."""
    point = np.asarray(point, float)
    ab = context["wall_ab"]
    denom = np.einsum("ij,ij->i", ab, ab)
    denom = np.maximum(denom, 1.0e-12)
    t = np.einsum(
        "ij,ij->i",
        point - context["wall_a"],
        ab,
    ) / denom
    t = np.clip(t, 0.0, 1.0)
    nearest = context["wall_a"] + t[:, None] * ab
    return float(np.linalg.norm(point - nearest, axis=1).min())


def _point_segment_clear(p, q, context, margin):
    """Check segment clearance conservatively using dense samples."""
    for alpha in np.linspace(0.0, 1.0, 15):
        if _clearance(p + alpha * (q - p), context) < margin:
            return False
    return True


def _inside(point, polygon):
    x, y = point
    inside = False
    for i, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(i + 1) % len(polygon)]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


def _outward_normal(mid, g1, g2, polygon):
    edge = _unit(np.asarray(g2, float) - np.asarray(g1, float))
    normal = np.array([-edge[1], edge[0]], float)
    centroid = np.mean(np.asarray(polygon, float), axis=0)
    if np.dot(mid + normal - centroid, normal) < 0.0:
        normal = -normal
    return _unit(normal)


def _sample_goals(walls, polygon, seed):
    """Sample five fixed goals distributed uniformly around the exterior.

    The five directions are equally spaced in azimuth around the polygon
    centroid, with a common random angular offset. Each radius extends beyond
    the polygon envelope by a random distance.
    """
    rng = np.random.default_rng(seed)
    polygon = np.asarray(polygon, float)
    centroid = polygon.mean(axis=0)
    offset = rng.uniform(0.0, 2.0 * math.pi / 5.0)
    goals = []
    for index in range(5):
        angle = offset + index * 2.0 * math.pi / 5.0
        direction = np.array([math.cos(angle), math.sin(angle)], float)
        projected = (polygon - centroid) @ direction
        envelope_radius = float(projected.max())
        radius = envelope_radius + rng.uniform(3.0, 7.0)
        candidate = centroid + radius * direction
        # Move outward if the selected point is too close to a sampled wall.
        for _ in range(50):
            if dist_point_segments(candidate, walls) >= 1.5 and not _inside(candidate, polygon):
                break
            radius += 0.5
            candidate = centroid + radius * direction
        else:
            raise RuntimeError("Could not place an exterior target point")
        goals.append(candidate)
    return goals


def _load_starts():
    data_dir = Path(__file__).resolve().parent / "data"
    with open(data_dir / "mc_random100.json", encoding="utf-8") as fh:
        rect = np.asarray(json.load(fh)["starts"], float)
    with open(data_dir / "hexagon_results.json", encoding="utf-8") as fh:
        hx = json.load(fh)
    hex_starts = np.asarray([item["start"] for item in hx["detail"]["3-paper_adaptive"]], float)
    return rect[:N_START], hex_starts[:N_START]


def _rect_context(gap):
    walls, obs, g1, g2, mid, goal_ref = bicycle_rect_geom(gap)
    polygon = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]])
    wall_array = [np.asarray(segment, float) for segment in walls]
    wall_a = np.asarray([segment[0] for segment in wall_array], float)
    wall_b = np.asarray([segment[1] for segment in wall_array], float)
    return dict(
        name="Rectangular enclosure",
        gap=float(gap),
        polygon=polygon,
        walls=walls,
        wall_a=wall_a,
        wall_b=wall_b,
        wall_ab=wall_b - wall_a,
        obs=np.asarray(obs, float),
        g1=np.asarray(g1, float),
        g2=np.asarray(g2, float),
        mid=np.asarray(mid, float),
        goal_ref=np.asarray(goal_ref, float),
    )


def _hex_context(gap):
    walls, obs, g1, g2, mid, goal_ref = bicycle_hex_geom(gap)
    polygon = np.array(
        [[0.0, 0.0], [16.0, 0.0], [23.0, 6.0], [17.0, 14.0], [5.0, 15.0], [-3.0, 7.0]],
        float,
    )
    wall_array = [np.asarray(segment, float) for segment in walls]
    wall_a = np.asarray([segment[0] for segment in wall_array], float)
    wall_b = np.asarray([segment[1] for segment in wall_array], float)
    return dict(
        name="Hexagonal enclosure",
        gap=float(gap),
        polygon=polygon,
        walls=walls,
        wall_a=wall_a,
        wall_b=wall_b,
        wall_ab=wall_b - wall_a,
        obs=np.asarray(obs, float),
        g1=np.asarray(g1, float),
        g2=np.asarray(g2, float),
        mid=np.asarray(mid, float),
        goal_ref=np.asarray(goal_ref, float),
    )


def _sa_repulsive(pos, obs, radius, gain):
    delta = pos - obs
    distance = np.linalg.norm(delta, axis=1)
    active = (distance > 1.0e-9) & (distance <= radius)
    if not np.any(active):
        return np.zeros(2)
    d = distance[active]
    mag = gain * np.maximum(1.0 / d - 1.0 / radius, 0.0) / d ** 2
    force = (mag[:, None] * delta[active] / d[:, None]).sum(axis=0)
    return force


def _sa_energy(point, goal, obs, context, cfg):
    repulsive = 0.0
    d = np.linalg.norm(np.asarray(obs, float) - point, axis=1)
    active = (d > 1.0e-9) & (d <= cfg["radius"])
    if np.any(active):
        repulsive = 0.5 * cfg["k_rep"] * np.sum((1.0 / d[active] - 1.0 / cfg["radius"]) ** 2)
    clearance = _clearance(point, context)
    penalty = 50.0 * max(0.0, R_SAFE + 0.05 - clearance) ** 2
    return 0.5 * cfg["k_att"] * float(np.dot(goal - point, goal - point)) + repulsive + penalty


def _sa_propose(pos, goal, obs, context, state, cfg):
    """SA proposal for a local temporary target."""
    rng = state["rng"]
    current_energy = _sa_energy(pos, goal, obs, context, cfg)
    candidates = []
    for _ in range(28):
        radius = rng.uniform(0.25, 1.5)
        angle = rng.uniform(-math.pi, math.pi)
        candidate = pos + radius * np.array([math.cos(angle), math.sin(angle)])
        if _clearance(candidate, context) < R_SAFE + 0.03:
            continue
        if not _point_segment_clear(pos, candidate, context, R_SAFE + 0.01):
            continue
        candidates.append(candidate)
    if not candidates:
        return None
    energies = np.array([_sa_energy(c, goal, obs, context, cfg) for c in candidates])
    order = np.argsort(energies)
    best = candidates[int(order[0])]
    best_energy = float(energies[int(order[0])])
    delta = best_energy - current_energy
    temperature = max(2.0, float(state["temperature"]))
    if delta <= 0.0 or rng.random() < math.exp(-min(delta / temperature, 700.0)):
        state["temperature"] = max(2.0, temperature * 0.85)
        return best
    # Avoid a wasted local-minimum event: select a low-energy candidate with
    # Metropolis sampling when the globally best candidate is rejected.
    top = order[: min(6, len(order))]
    weights = np.exp(-(energies[top] - energies[top].min()) / temperature)
    weights = weights / weights.sum()
    idx = int(rng.choice(top, p=weights))
    state["temperature"] = max(2.0, temperature * 0.85)
    return candidates[idx]


def _sa_force(pos, heading, goal, obs, context, cfg, state):
    active_target = state["active_target"] if state["active_target"] is not None else goal
    attractive = cfg["k_att"] * (active_target - pos)
    attr_norm = float(np.linalg.norm(attractive))
    if attr_norm > cfg["lookahead"]:
        attractive = attractive * cfg["lookahead"] / attr_norm
    repulsive = _sa_repulsive(pos, obs, cfg["radius"], cfg["k_rep"])
    raw = attractive + repulsive
    direction = _unit(raw)
    if np.linalg.norm(direction) < 1.0e-12:
        direction = _unit(active_target - pos)

    # Two-rule fuzzy correction: turn away from the closer side and reduce the
    # lateral gain as the left/right distances become balanced.
    delta = obs - pos
    distance = np.linalg.norm(delta, axis=1)
    active = (distance > 1.0e-9) & (distance <= cfg["radius"])
    lateral = np.zeros(2)
    if np.any(active):
        side = direction[0] * delta[active, 1] - direction[1] * delta[active, 0]
        left = distance[active][side > 0.0]
        right = distance[active][side <= 0.0]
        d_left = float(left.min()) if left.size else cfg["radius"]
        d_right = float(right.min()) if right.size else cfg["radius"]
        bias = (d_right - d_left) / (d_right + d_left + 1.0e-6)
        perp = np.array([-direction[1], direction[0]], float)
        lateral = -cfg["fuzzy_gain"] * bias * perp * min(float(np.linalg.norm(raw)), 1.0)

    force = raw + lateral
    displacement_steps = state["low_motion_steps"]
    moving_norm = float(np.linalg.norm(force))
    state["low_motion_steps"] = displacement_steps + 1 if moving_norm < 0.035 else 0
    trapped = moving_norm < 0.01 or state["low_motion_steps"] >= 10

    if state["active_target"] is not None:
        state["target_steps"] -= 1
        if np.linalg.norm(pos - state["active_target"]) < 0.45 or state["target_steps"] <= 0:
            state["active_target"] = None
            state["target_steps"] = 0

    if trapped and state["active_target"] is None:
        state["low_motion_steps"] = 0
        gap_cfg = dict(DEFAULT9)
        gap_cfg.update(N=72, p0=3.5, wp_radius=0.3)
        waypoint = gap_waypoint(pos, obs, gap_cfg)
        proposal_goal = goal if waypoint is None else waypoint
        proposal = _sa_propose(pos, proposal_goal, obs, context, state, cfg)
        if proposal is None:
            proposal = waypoint
        if proposal is not None:
            state["active_target"] = np.asarray(proposal, float)
            state["target_steps"] = 24
    return force


def _make_robot(model, start):
    if model == "Holonomic":
        return HolonomicRobot(start, dt=DT, speed_max=V_MAX)
    return Bicycle(start, L=0.1, dt=DT, speed_max=V_MAX, speed_min=-1.0)


def _simulate_one(geometry_key, goal_index, method, model, start_index):
    context = _DATA[geometry_key]
    start = context["starts"][start_index]
    goal = context["goals"][goal_index]
    walls = context["walls"]
    obs = context["obs"]
    g1, g2 = context["g1"], context["g2"]
    mid = context["mid"]
    robot = _make_robot(model, start)
    trail = [robot.pos.copy()] if method == "VRF-APF" else None
    min_clear = _clearance(robot.pos, context)
    hit = None
    simulation_start = time.perf_counter()

    lam = 0.8
    state = {}
    if method == "SOPC-APF":
        cfg = dict(
            DEFAULT,
            Rp=4.0,
            rs=0.5,
            recompute_vgoal=True,
            fr2_dir="-target",
            att_target="current",
            ra_target="real",
        )
        state = {"vgoal": None, "restricted": []}
    elif method == "DIT-APF":
        state = {
            "k_rep": K_REP[0],
            "k_attr": K_ATTR[1],
            "k_inertia": 0.5,
            "k_dist": K_DIST[0],
            "virtual": [],
            "recent_lm": 0.0,
            "hist_pos": [robot.pos.copy()],
            "hist_head": [],
            "vel_hist": [],
        }
    elif method == "RV-APF":
        state = {"wp": None}
        cfg = dict(DEFAULT9)
    elif method == "SA-MAPF":
        seed = (
            (0 if geometry_key == "rect" else 100000)
            + 10000 * goal_index
            + 1000 * METHODS.index(method)
            + start_index
            + (50000 if model == "Simplified bicycle" else 0)
        )
        state = {
            "active_target": None,
            "target_steps": 0,
            "low_motion_steps": 0,
            "temperature": 50.0,
            "rng": np.random.default_rng(seed),
        }
        cfg = dict(
            k_att=1.2,
            k_rep=8.0,
            radius=2.5,
            lookahead=4.0,
            fuzzy_gain=0.65,
        )
    elif method == "VRF-APF":
        pass
    else:
        raise ValueError(method)

    force_steps = 0
    for k in range(MAX_STEPS):
        current_heading = float(
            getattr(robot, "heading", getattr(robot, "theta", 0.0))
        )
        if method == "SOPC-APF":
            force = force_ref8(robot.pos, goal, obs, cfg, state)
        elif method == "DIT-APF":
            if state["recent_lm"] < DT:
                flag, virtual_position = detect_lm(
                    robot.pos, state["hist_pos"], state["hist_head"]
                )
                if flag:
                    state["recent_lm"] = 2.0
                    if virtual_position is not None:
                        state["virtual"].append(np.asarray(virtual_position, float))
            else:
                state["recent_lm"] -= DT
            update_coeffs(
                state,
                DT < state["recent_lm"] <= 2.0,
                robot.pos,
                goal,
            )
            all_obs = (
                np.vstack([obs, np.asarray(state["virtual"])])
                if state["virtual"]
                else obs
            )
            repulsive, tangential = ref11_repulsive(
                robot.pos,
                all_obs,
                state["k_rep"],
                state["k_dist"],
                current_heading,
            )
            attractive = ref11_attractive(robot.pos, goal, state["k_attr"])
            inertia = ref11_inertia(
                state["vel_hist"],
                state["k_inertia"],
                robot.pos,
                goal,
            )
            force = attractive + repulsive + tangential + inertia
        elif method == "RV-APF":
            force = force_ref12(robot.pos, goal, obs, cfg, state)
        elif method == "SA-MAPF":
            force = _sa_force(
                robot.pos,
                current_heading,
                goal,
                obs,
                context,
                cfg,
                state,
            )
        else:
            if k and k % 50 == 0 and len(trail) > 50:
                if np.linalg.norm(robot.pos - trail[-51]) < 0.1 and lam > 0.3:
                    lam = max(0.3, lam - 0.1)
            force = force_proposed(robot.pos, obs, lam)

        previous = robot.pos.copy()
        previous_heading = current_heading
        robot.step(force)
        force_steps += 1
        new_position = robot.pos.copy()
        if trail is not None:
            trail.append(new_position)
        min_clear = min(min_clear, _clearance(new_position, context))

        if method == "DIT-APF":
            state["hist_pos"].append(new_position.copy())
            state["hist_head"].append(float(previous_heading))
            state["vel_hist"].append(new_position - previous)
            if len(state["vel_hist"]) > int(T_INERTIA / DT):
                state["vel_hist"].pop(0)

        hit = crosses(previous, new_position, g1, g2)
        if hit is not None:
            break
    elapsed = time.perf_counter() - simulation_start

    deviation = None if hit is None else float(np.linalg.norm(hit - mid))
    collision = bool(min_clear < R_SAFE)
    escaped = hit is not None
    safe_success = bool(escaped and not collision)
    return {
        "geometry": context["name"],
        "geometry_key": geometry_key,
        "goal_index": goal_index,
        "goal": [float(goal[0]), float(goal[1])],
        "method": method,
        "model": model,
        "start_index": start_index,
        "escaped": escaped,
        "collision": collision,
        "safe_success": safe_success,
        "deviation": deviation,
        "steps": force_steps,
        "elapsed": elapsed,
        "min_clear": float(min_clear),
    }


def _simulate_task(task):
    return _simulate_one(*task)


def _aggregate(detail):
    rows = []
    for geometry_key in _DATA:
        for goal_index in range(5):
            for method in METHODS:
                for model in MODELS:
                    subset = [
                        item
                        for item in detail
                        if item["geometry_key"] == geometry_key
                        and item["goal_index"] == goal_index
                        and item["method"] == method
                        and item["model"] == model
                    ]
                    safe = [item for item in subset if item["safe_success"]]
                    total_steps = sum(item["steps"] for item in subset)
                    total_time = sum(item["elapsed"] for item in subset)
                    rows.append(
                        {
                            "geometry": _DATA[geometry_key]["name"],
                            "geometry_key": geometry_key,
                            "goal_index": goal_index,
                            "goal": _DATA[geometry_key]["goals"][goal_index].tolist(),
                            "method": method,
                            "model": model,
                            "n": len(subset),
                            "success": len(safe),
                            "collisions": sum(item["collision"] for item in subset),
                            "mean_deviation": (
                                float(np.mean([item["deviation"] for item in safe]))
                                if safe
                                else None
                            ),
                            "mean_steps": (
                                float(np.mean([item["steps"] for item in safe]))
                                if safe
                                else None
                            ),
                            "per_step_ms": (
                                1000.0 * total_time / total_steps if total_steps else None
                            ),
                        }
                    )
    return rows


def _fmt(value, digits, suffix=""):
    if value is None:
        return "—"
    return f"{value:.{digits}f}{suffix}"


def _write_docx(rows, output):
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.enum.table import WD_ALIGN_VERTICAL
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt

    document = Document()
    section = document.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width
    section.left_margin = Cm(1.5)
    section.right_margin = Cm(1.5)
    section.top_margin = Cm(1.5)
    section.bottom_margin = Cm(1.5)

    styles = document.styles
    styles["Normal"].font.name = "Times New Roman"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    styles["Normal"].font.size = Pt(9)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("五种U型封闭区逃逸方法的五组外围目标点仿真对比")
    run.bold = True
    run.font.size = Pt(16)

    note = document.add_paragraph()
    note.add_run(
        "说明：开口宽度分别取 3、5、8、10 m；每种场景使用论文第3节的100个内部随机起点；"
        "碰撞阈值为0.5 m。每类场景固定5个目标点，目标点按方位角等间隔分布在图形外围，"
        "同一目标点贯穿四种开口宽度；固定随机种子为 20261023。"
        "成功穿越指无碰撞穿出开口；平均偏差、"
        "迭代步数均按成功穿越样本统计；单步耗时按全部仿真步数统计。"
        "VRF-APF取λ0=0.8、Δλ=0.1、λmin=0.3、停滞窗口W=50步、位移阈值ε=0.1 m；"
        "DIT-APF采用原文dynamic+tangential+inertial组合；其他方法使用原文或等价复现参数。"
    )

    abbreviations = document.add_paragraph()
    abbreviations.add_run(
        "方法：SOPC-APF—预测碰撞与虚拟目标势场法；"
        "DIT-APF—动态参数、切向力与惯性力组合方法；"
        "RV-APF—旋转斥力矢量方法；"
        "SA-MAPF—虚拟目标、模拟退火与模糊修正方法；"
        "VRF-APF—本文向量斥力方法。"
    )

    def set_cell_text(cell, text, bold=False, size=8.5, align=WD_ALIGN_PARAGRAPH.CENTER):
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = align
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(text))
        r.bold = bold
        r.font.size = Pt(size)
        r.font.name = "Times New Roman"
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    def shade(cell, color="D9EAF7"):
        tc_pr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), color)
        tc_pr.append(shd)

    def set_repeat_header(row):
        tr_pr = row._tr.get_or_add_trPr()
        tbl_header = OxmlElement("w:tblHeader")
        tbl_header.set(qn("w:val"), "true")
        tr_pr.append(tbl_header)

    # Goal-coordinate summary tables. Targets are fixed across opening widths.
    for geometry_prefix, heading in (("rect", "长方形封闭区"), ("hex", "六边形封闭区")):
        geometry_key = f"{geometry_prefix}-{int(GAPS[0])}"
        p = document.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        r = p.add_run(f"{heading}固定外围均匀随机目标点")
        r.bold = True
        r.font.size = Pt(11)
        gt = document.add_table(rows=2, cols=6)
        gt.style = "Table Grid"
        for j, text in enumerate(["目标点", "G1", "G2", "G3", "G4", "G5"]):
            set_cell_text(gt.cell(0, j), text, bold=True)
            shade(gt.cell(0, j), "E7E6E6")
        set_cell_text(gt.cell(1, 0), "坐标 (x, y)/m", bold=True)
        shade(gt.cell(1, 0), "E7E6E6")
        goals = _DATA[geometry_key]["goals"]
        for j, goal in enumerate(goals, start=1):
            set_cell_text(gt.cell(1, j), f"({goal[0]:.2f}, {goal[1]:.2f})")

    table_no = 1
    for geometry_prefix, geometry_name in (("rect", "长方形封闭区"), ("hex", "六边形封闭区")):
        representative_key = f"{geometry_prefix}-{int(GAPS[0])}"
        goals = _DATA[representative_key]["goals"]
        p = document.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        r = p.add_run(f"{geometry_name}固定目标点、不同开口宽度下的五方法对比")
        r.bold = True
        r.font.size = Pt(12)

        for goal_index in range(5):
            goal = goals[goal_index]
            cap = document.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
            cap.paragraph_format.space_before = Pt(7)
            cap.paragraph_format.space_after = Pt(2)
            rr = cap.add_run(
                f"表 A{table_no}  {geometry_name}目标点G{goal_index + 1} "
                f"({goal[0]:.2f}, {goal[1]:.2f}) m下不同开口宽度的五方法对比"
            )
            rr.bold = True

            table = document.add_table(rows=2 + len(GAPS) * len(METHODS), cols=12)
            table.style = "Table Grid"
            table.autofit = True
            table.allow_autofit = True

            # Two-level header, following the row structure of Table 5 while
            # placing the two kinematic models side by side under each metric.
            table.cell(0, 0).merge(table.cell(1, 0))
            set_cell_text(table.cell(0, 0), "开口宽度\nGap/m", bold=True)
            table.cell(0, 1).merge(table.cell(1, 1))
            set_cell_text(table.cell(0, 1), "方法\nMethod", bold=True)
            metrics = [
                "成功穿越\nEscapes/100",
                "碰撞次数\nCollisions",
                "平均偏差\nd/m",
                "迭代步数\nSteps",
                "单步耗时\nTime/ms",
            ]
            for metric_index, text in enumerate(metrics):
                first, second = 2 + 2 * metric_index, 3 + 2 * metric_index
                table.cell(0, first).merge(table.cell(0, second))
                set_cell_text(table.cell(0, first), text, bold=True)
                set_cell_text(table.cell(1, first), "全向\nHolonomic", bold=True)
                set_cell_text(table.cell(1, second), "自行车\nBicycle", bold=True)
            for cell in table.rows[0].cells + table.rows[1].cells:
                shade(cell)
            set_repeat_header(table.rows[0])
            set_repeat_header(table.rows[1])

            for gap_index, gap in enumerate(GAPS):
                geometry_key = f"{geometry_prefix}-{int(gap)}"
                first_row = 2 + gap_index * len(METHODS)
                gap_cell = table.cell(first_row, 0).merge(
                    table.cell(first_row + len(METHODS) - 1, 0)
                )
                set_cell_text(gap_cell, f"{gap:.0f}", bold=True)
                shade(gap_cell, "F2F2F2")
                for method_index, method in enumerate(METHODS):
                    row_index = first_row + method_index
                    set_cell_text(
                        table.cell(row_index, 1),
                        method,
                        align=WD_ALIGN_PARAGRAPH.LEFT,
                    )
                    record_h = next(
                        item
                        for item in rows
                        if item["geometry_key"] == geometry_key
                        and item["goal_index"] == goal_index
                        and item["method"] == method
                        and item["model"] == "Holonomic"
                    )
                    record_b = next(
                        item
                        for item in rows
                        if item["geometry_key"] == geometry_key
                        and item["goal_index"] == goal_index
                        and item["method"] == method
                        and item["model"] == "Simplified bicycle"
                    )
                    for metric_index in range(5):
                        if metric_index == 0:
                            value_h = f"{record_h['success']}/100"
                            value_b = f"{record_b['success']}/100"
                        elif metric_index == 1:
                            value_h = str(record_h["collisions"])
                            value_b = str(record_b["collisions"])
                        elif metric_index == 2:
                            value_h = _fmt(record_h["mean_deviation"], 3)
                            value_b = _fmt(record_b["mean_deviation"], 3)
                        elif metric_index == 3:
                            value_h = _fmt(record_h["mean_steps"], 1)
                            value_b = _fmt(record_b["mean_steps"], 1)
                        else:
                            value_h = _fmt(record_h["per_step_ms"], 4)
                            value_b = _fmt(record_b["per_step_ms"], 4)
                        set_cell_text(table.cell(row_index, 2 + 2 * metric_index), value_h)
                        set_cell_text(table.cell(row_index, 3 + 2 * metric_index), value_b)
            table_no += 1

    document.save(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-starts", type=int, default=N_START)
    parser.add_argument("--workers", type=int, default=max(1, min(8, mp.cpu_count() or 1)))
    parser.add_argument(
        "--outdir",
        default=str(
            Path(__file__).resolve().parent
            / "outputs"
            / "five_methods_goals_all_gaps"
        ),
    )
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    rect_starts, hex_starts = _load_starts()
    rect_seed_context = _rect_context(GAPS[0])
    hex_seed_context = _hex_context(GAPS[0])
    rect_goals = _sample_goals(
        rect_seed_context["walls"],
        rect_seed_context["polygon"],
        GOAL_SEED,
    )
    hex_goals = _sample_goals(
        hex_seed_context["walls"],
        hex_seed_context["polygon"],
        GOAL_SEED + 1,
    )
    for gap_index, gap in enumerate(GAPS):
        rect = _rect_context(gap)
        hx = _hex_context(gap)
        rect["starts"] = rect_starts[: args.n_starts]
        hx["starts"] = hex_starts[: args.n_starts]
        rect["goals"] = [goal.copy() for goal in rect_goals]
        hx["goals"] = [goal.copy() for goal in hex_goals]
        _DATA[f"rect-{int(gap)}"] = rect
        _DATA[f"hex-{int(gap)}"] = hx
    ordered = {
        **{f"rect-{int(gap)}": _DATA[f"rect-{int(gap)}"] for gap in GAPS},
        **{f"hex-{int(gap)}": _DATA[f"hex-{int(gap)}"] for gap in GAPS},
    }
    _DATA.clear()
    _DATA.update(ordered)

    tasks = [
        (geometry_key, goal_index, method, model, start_index)
        for geometry_key in _DATA
        for goal_index in range(5)
        for method in METHODS
        for model in MODELS
        for start_index in range(args.n_starts)
    ]
    print(f"running {len(tasks)} simulations with {args.workers} workers", flush=True)
    context = mp.get_context("fork")
    detail = []
    completed = 0
    with context.Pool(processes=args.workers) as pool:
        for result in pool.imap_unordered(_simulate_task, tasks, chunksize=4):
            detail.append(result)
            completed += 1
            if completed % 500 == 0 or completed == len(tasks):
                print(f"completed {completed}/{len(tasks)}", flush=True)

    detail.sort(
        key=lambda item: (
            item["geometry_key"],
            item["goal_index"],
            METHODS.index(item["method"]),
            MODELS.index(item["model"]),
            item["start_index"],
        )
    )
    rows = _aggregate(detail)

    json_path = os.path.join(args.outdir, "five_methods_goals_results.json")
    csv_path = os.path.join(args.outdir, "five_methods_goals_results.csv")
    docx_path = os.path.join(args.outdir, "五种方法五组外围目标点仿真对比表.docx")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "configuration": {
                    "opening_widths_m": list(GAPS),
                    "n_starts": args.n_starts,
                    "max_steps": MAX_STEPS,
                    "dt_s": DT,
                    "v_max_m_s": V_MAX,
                    "collision_clearance_m": R_SAFE,
                    "goal_seed": GOAL_SEED,
                    "methods": list(METHODS),
                    "models": list(MODELS),
                },
                "fixed_goals": {
                    "rect": [goal.tolist() for goal in rect_goals],
                    "hex": [goal.tolist() for goal in hex_goals],
                },
                "goals_by_opening": {
                    key: [goal.tolist() for goal in value["goals"]]
                    for key, value in _DATA.items()
                },
                "summary": rows,
                "detail": detail,
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    _write_docx(rows, docx_path)
    print(json_path, flush=True)
    print(csv_path, flush=True)
    print(docx_path, flush=True)


if __name__ == "__main__":
    main()
