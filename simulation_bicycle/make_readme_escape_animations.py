# -*- coding: utf-8 -*-
"""Generate README animations for one safe VRF-APF escape in each test scene."""

from __future__ import annotations

import io
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mplconfig")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import five_methods_goal_sim as sim2d
import three_d_five_methods_goal_sim as sim3d


OUT = ROOT / "outputs" / "escape_animations"
GAP = 5.0
START_INDEX = 0
FRAME_COUNT = 52
FRAME_MS = 110

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "wall": "#111111",
    "opening": "#D62728",
    "path": "#0077BB",
    "robot": "#D95F02",
    "start": "#2CA02C",
    "face": "#AFC8DD",
}


def _resampled_index(frame_index: int, path_length: int, total_frames: int) -> int:
    if path_length <= 1:
        return 0
    return min(path_length - 1, round(frame_index / (total_frames - 1) * (path_length - 1)))


def _save_gif(frames: list[Image.Image], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Hold the final configuration briefly so the exit remains visible.
    frames = frames + [frames[-1].copy() for _ in range(6)]
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=FRAME_MS,
        loop=0,
        optimize=True,
        disposal=2,
    )
    print(path)


def _capture(fig):
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(rgba[:, :, :3].copy())


def simulate_2d(geometry: str, model: str, starts):
    context = sim2d._rect_context(GAP) if geometry == "rect" else sim2d._hex_context(GAP)
    start = np.asarray(starts[START_INDEX], float)
    robot = sim2d._make_robot(model, start)
    path = [robot.pos.copy()]
    lam = 0.8
    hit = None
    for k in range(sim2d.MAX_STEPS):
        if k and k % 50 == 0 and len(path) > 50:
            if np.linalg.norm(robot.pos - path[-51]) < 0.1 and lam > 0.3:
                lam = max(0.3, lam - 0.1)
        force = sim2d.force_proposed(robot.pos, context["obs"], lam)
        previous = robot.pos.copy()
        robot.step(force)
        new_position = robot.pos.copy()
        path.append(new_position)
        hit = sim2d.crosses(previous, new_position, context["g1"], context["g2"])
        if hit is not None:
            path[-1] = np.asarray(hit, float)
            break
    if hit is None:
        raise RuntimeError(f"{geometry} / {model} did not escape")
    return context, np.asarray(path, float)


def render_2d(geometry: str, starts, filename: str):
    holonomic_context, holonomic_path = simulate_2d(geometry, "Holonomic", starts)
    bicycle_context, bicycle_path = simulate_2d(geometry, "Simplified bicycle", starts)
    if geometry == "rect":
        label = "Rectangular enclosure"
    else:
        label = "Hexagonal enclosure"

    context = holonomic_context
    polygon = np.asarray(context["polygon"], float)
    walls = context["walls"]
    start = holonomic_path[0]
    g1, g2 = context["g1"], context["g2"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.35), sharex=True, sharey=True)
    artists = []
    for ax, model, path in (
        (axes[0], "Holonomic", holonomic_path),
        (axes[1], "Simplified bicycle", bicycle_path),
    ):
        ax.fill(polygon[:, 0], polygon[:, 1], color="#F5F7F9", zorder=0)
        for p, q in walls:
            ax.plot([p[0], q[0]], [p[1], q[1]], color=COLORS["wall"], lw=2.4, zorder=2)
        ax.plot([g1[0], g2[0]], [g1[1], g2[1]], color=COLORS["opening"], lw=4.2, zorder=3)
        ax.scatter([start[0]], [start[1]], marker="*", s=150, color=COLORS["start"], edgecolor="black", linewidth=0.6, zorder=6)
        trail, = ax.plot([], [], color=COLORS["path"], lw=1.8, zorder=4)
        robot, = ax.plot([], [], marker="o", ms=8, color=COLORS["robot"], markeredgecolor="black", zorder=7)
        status = ax.text(
            0.02,
            0.97,
            "",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            color="#444444",
        )
        ax.set_title(f"{label} | {model}")
        ax.set_xlabel("x/m")
        ax.set_ylabel("y/m")
        ax.set_aspect("equal", adjustable="box")
        x_min, x_max = polygon[:, 0].min(), polygon[:, 0].max()
        y_min, y_max = polygon[:, 1].min(), polygon[:, 1].max()
        ax.set_xlim(x_min - 2.0, x_max + 2.0)
        ax.set_ylim(y_min - 1.5, y_max + 1.5)
        ax.grid(True, color="#DDDDDD", linewidth=0.45, alpha=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        artists.append((path, trail, robot, status))

    fig.suptitle(
        f"VRF-APF | opening = {GAP:g} m | start #{START_INDEX + 1}",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    frames = []
    max_steps = max(len(holonomic_path), len(bicycle_path)) - 1
    for frame_index in range(FRAME_COUNT):
        absolute_step = round(frame_index / (FRAME_COUNT - 1) * max_steps)
        for path, trail, robot, status in artists:
            current = min(absolute_step, len(path) - 1)
            trail.set_data(path[: current + 1, 0], path[: current + 1, 1])
            robot.set_data([path[current, 0]], [path[current, 1]])
            steps = len(path) - 1
            status.set_text("Escaped" if current >= steps else f"Step {current}/{steps}")
        frames.append(_capture(fig))
    plt.close(fig)
    _save_gif(frames, OUT / filename)


def simulate_3d(geometry: str, model: str):
    context = sim3d._CONTEXTS[(geometry, GAP)]
    start = np.asarray(context["starts"][START_INDEX], float)
    robot = (
        sim3d.HolonomicRobot3D(start)
        if model == "Holonomic"
        else sim3d.YawPitchNonholonomic3D(start)
    )
    path = [robot.pos.copy()]
    lam = 0.8
    hit = None
    for step_index in range(sim3d.MAX_STEPS):
        force = sim3d.force_vrf(robot.pos, context["obstacles"], lam)
        previous = robot.pos.copy()
        moved, _ = robot.step(force)
        if not moved:
            break
        new_position = robot.pos.copy()
        path.append(new_position)
        hit = sim3d.P.cross_opening(
            previous,
            new_position,
            context["side"],
            context["center"],
            context["gap"],
        )
        if hit is not None:
            path[-1] = np.asarray(hit, float)
            break
        if step_index > 0 and step_index % 50 == 0 and len(path) > 50:
            if np.linalg.norm(robot.pos - path[-51]) < 0.1:
                lam = max(0.3, lam - 0.1)
    if hit is None:
        raise RuntimeError(f"{geometry} / {model} did not escape")
    return context, np.asarray(path, float)


def _opening_corners(context):
    side = context["side"]
    center = context["center"]
    half = context["gap"] / 2.0
    corners = []
    for du, dv in ((-half, -half), (half, -half), (half, half), (-half, half)):
        corners.append(
            side.o
            + (center[0] + du) * side.u
            + (center[1] + dv) * side.w
        )
    return corners


def render_3d(geometry: str, filename: str):
    sim3d.initialize_contexts(geometries=(geometry,), gaps=(GAP,))
    holo_context, holo_path = simulate_3d(geometry, "Holonomic")
    ypn_context, ypn_path = simulate_3d(geometry, "3D-YPN")
    context = holo_context
    label = "Cuboid enclosure" if geometry == "cuboid" else "Hexagonal-frustum enclosure"

    all_vertices = np.vstack([np.vstack([face.v for face in context["faces"]])])
    lo = all_vertices.min(axis=0)
    hi = all_vertices.max(axis=0)
    margin = np.array([1.2, 1.2, 1.0])
    opening = _opening_corners(context)
    start = holo_path[0]

    fig = plt.figure(figsize=(12.4, 5.6), facecolor="white")
    axes = [
        fig.add_subplot(1, 2, 1, projection="3d"),
        fig.add_subplot(1, 2, 2, projection="3d"),
    ]
    artists = []
    for ax, model, path in (
        (axes[0], "Holonomic", holo_path),
        (axes[1], "3D-YPN", ypn_path),
    ):
        polygons = [[point for point in face.v] for face in context["faces"]]
        ax.add_collection3d(
            Poly3DCollection(
                polygons,
                facecolors=COLORS["face"],
                edgecolors="none",
                alpha=0.08,
            )
        )
        for face in context["faces"]:
            pts = np.asarray(list(face.v) + [face.v[0]], float)
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=COLORS["wall"], lw=1.1)
        ax.add_collection3d(
            Poly3DCollection(
                [opening],
                facecolors=COLORS["opening"],
                edgecolors=COLORS["opening"],
                linewidths=2.0,
                alpha=0.28,
            )
        )
        ax.scatter(
            [start[0]],
            [start[1]],
            [start[2]],
            marker="*",
            s=90,
            color=COLORS["start"],
            edgecolor="black",
            linewidth=0.5,
            depthshade=False,
        )
        trail, = ax.plot([], [], [], color=COLORS["path"], lw=1.7)
        robot, = ax.plot(
            [],
            [],
            [],
            marker="o",
            markersize=6.5,
            color=COLORS["robot"],
            markeredgecolor="black",
        )
        status = ax.text2D(
            0.02,
            0.96,
            "",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
            color="#444444",
        )
        ax.set_xlim(lo[0] - margin[0], hi[0] + margin[0])
        ax.set_ylim(lo[1] - margin[1], hi[1] + margin[1])
        ax.set_zlim(lo[2] - margin[2], hi[2] + margin[2])
        ax.set_box_aspect(tuple(np.maximum(hi - lo, 0.1)))
        ax.view_init(elev=21, azim=-57)
        ax.set_proj_type("ortho")
        ax.set_xlabel("x/m")
        ax.set_ylabel("y/m")
        ax.set_zlabel("z/m")
        ax.tick_params(labelsize=8)
        ax.set_title(f"{label} | {model}")
        ax.grid(True, color="#D8D8D8", linewidth=0.45, alpha=0.65)
        artists.append((path, trail, robot, status))

    fig.suptitle(
        f"VRF-APF | opening = {GAP:g} m | start #{START_INDEX + 1}",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    frames = []
    max_steps = max(len(holo_path), len(ypn_path)) - 1
    for frame_index in range(FRAME_COUNT):
        absolute_step = round(frame_index / (FRAME_COUNT - 1) * max_steps)
        for path, trail, robot, status in artists:
            current = min(absolute_step, len(path) - 1)
            trail.set_data(path[: current + 1, 0], path[: current + 1, 1])
            trail.set_3d_properties(path[: current + 1, 2])
            robot.set_data([path[current, 0]], [path[current, 1]])
            robot.set_3d_properties([path[current, 2]])
            steps = len(path) - 1
            status.set_text("Escaped" if current >= steps else f"Step {current}/{steps}")
        frames.append(_capture(fig))
    plt.close(fig)
    _save_gif(frames, OUT / filename)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rect_starts, hex_starts = sim2d._load_starts()
    render_2d("rect", rect_starts, "rect_5m_holonomic_vs_bicycle.gif")
    render_2d("hex", hex_starts, "hex_5m_holonomic_vs_bicycle.gif")
    render_3d("cuboid", "cuboid_5m_holonomic_vs_3d_ypn.gif")
    render_3d("hex_frustum", "hex_frustum_5m_holonomic_vs_3d_ypn.gif")


if __name__ == "__main__":
    main()
