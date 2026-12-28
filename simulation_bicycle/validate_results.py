# -*- coding: utf-8 -*-
"""Validate the archived 2D and 3D benchmark results.

The checks cover the manuscript terminology, experiment size, model labels,
and agreement between per-run records, aggregate summaries, and the 2D CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


METHODS = ("SOPC-APF", "DIT-APF", "RV-APF", "SA-MAPF", "VRF-APF")
GAPS = (3.0, 5.0, 8.0, 10.0)
N_STARTS = 100
EXPECTED_GROUPS = 2 * 4 * 5 * len(METHODS) * 2
EXPECTED_RUNS_PER_DIMENSION = EXPECTED_GROUPS * N_STARTS


def _close(left, right):
    if left is None or right is None:
        return left is right
    return math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-12)


def _aggregate(details, dimension):
    groups = defaultdict(list)
    for item in details:
        location = (
            item.get("geometry_key")
            if dimension == "2D"
            else float(item["gap"])
        )
        key = (
            item["geometry"],
            location,
            int(item["goal_index"]),
            item["method"],
            item["model"],
        )
        groups[key].append(item)

    rows = {}
    for key, values in groups.items():
        safe = [item for item in values if item["safe_success"]]
        total_steps = sum(item["steps"] for item in values)
        total_elapsed = sum(item["elapsed"] for item in values)
        rows[key] = {
            "n": len(values),
            "success": len(safe),
            "collisions": sum(bool(item["collision"]) for item in values),
            "mean_deviation": (
                sum(item["deviation"] for item in safe) / len(safe)
                if safe
                else None
            ),
            "mean_steps": (
                sum(item["steps"] for item in safe) / len(safe)
                if safe
                else None
            ),
            "per_step_ms": (
                1000.0 * total_elapsed / total_steps
                if total_steps
                else None
            ),
            "start_indexes": {int(item["start_index"]) for item in values},
            "stop_reasons": {item.get("stop_reason") for item in values},
        }
    return rows


def _load_results(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def validate_dimension(path, dimension):
    data = _load_results(path)
    expected_models = (
        ("Holonomic", "Simplified bicycle")
        if dimension == "2D"
        else ("Holonomic", "3D-YPN")
    )
    expected_geometries = (
        {"Rectangular enclosure", "Hexagonal enclosure"}
        if dimension == "2D"
        else {"cuboid", "hex_frustum"}
    )

    configuration = data["configuration"]
    if tuple(float(value) for value in configuration["opening_widths_m"]) != GAPS:
        raise AssertionError(f"{dimension}: opening widths differ")
    if tuple(configuration["methods"]) != METHODS:
        raise AssertionError(f"{dimension}: method list differs")
    if tuple(configuration["models"]) != expected_models:
        raise AssertionError(f"{dimension}: model list differs")
    if int(configuration["n_starts"]) != N_STARTS:
        raise AssertionError(f"{dimension}: start count differs")
    if int(configuration["max_steps"]) != 3000:
        raise AssertionError(f"{dimension}: iteration limit differs")

    details = data["detail"]
    summary = data["summary"]
    if len(details) != EXPECTED_RUNS_PER_DIMENSION:
        raise AssertionError(f"{dimension}: unexpected per-run record count")
    if len(summary) != EXPECTED_GROUPS:
        raise AssertionError(f"{dimension}: unexpected aggregate row count")

    detail_geometries = {item["geometry"] for item in details}
    detail_models = {item["model"] for item in details}
    if detail_geometries != expected_geometries:
        raise AssertionError(
            f"{dimension}: geometry labels differ: {sorted(detail_geometries)}"
        )
    if detail_models != set(expected_models):
        raise AssertionError(
            f"{dimension}: model labels differ: {sorted(detail_models)}"
        )

    recomputed = _aggregate(details, dimension)
    if len(recomputed) != EXPECTED_GROUPS:
        raise AssertionError(f"{dimension}: aggregate key count differs")

    expected_start_indexes = set(range(N_STARTS))
    seen_keys = set()
    for row in summary:
        location = (
            row.get("geometry_key")
            if dimension == "2D"
            else float(row["gap"])
        )
        key = (
            row["geometry"],
            location,
            int(row["goal_index"]),
            row["method"],
            row["model"],
        )
        if key in seen_keys:
            raise AssertionError(f"{dimension}: duplicate aggregate row {key}")
        seen_keys.add(key)
        expected = recomputed[key]
        for field in (
            "n",
            "success",
            "collisions",
            "mean_deviation",
            "mean_steps",
            "per_step_ms",
        ):
            if not _close(row[field], expected[field]):
                raise AssertionError(
                    f"{dimension}: {field} mismatch for {key}: "
                    f"summary={row[field]!r}, recomputed={expected[field]!r}"
                )
        if expected["start_indexes"] != expected_start_indexes:
            raise AssertionError(f"{dimension}: start-index coverage differs for {key}")

    if seen_keys != set(recomputed):
        raise AssertionError(f"{dimension}: summary and detail keys differ")

    safe_successes = sum(item["safe_success"] for item in details)
    collisions = sum(bool(item["collision"]) for item in details)
    print(
        f"{dimension}: {len(details):,} runs, {len(summary)} aggregate rows, "
        f"safe successes={safe_successes:,}, collisions={collisions:,}"
    )
    return data


def validate_2d_csv(path, data):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(data["summary"]):
        raise AssertionError("2D CSV row count differs from JSON summary")
    if {row["geometry"] for row in rows} != {
        "Rectangular enclosure",
        "Hexagonal enclosure",
    }:
        raise AssertionError("2D CSV geometry labels differ")
    if {row["model"] for row in rows} != {"Holonomic", "Simplified bicycle"}:
        raise AssertionError("2D CSV model labels differ")
    print(f"2D CSV: {len(rows)} aggregate rows validated")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
    )
    args = parser.parse_args()
    simulation = args.project_root / "simulation_bicycle"
    results_2d = (
        simulation
        / "outputs"
        / "five_methods_goals_all_gaps"
        / "five_methods_goals_results.json"
    )
    results_2d_csv = results_2d.with_suffix(".csv")
    results_3d = (
        simulation
        / "outputs"
        / "three_d_five_methods"
        / "three_d_five_methods_results.json"
    )

    data_2d = validate_dimension(results_2d, "2D")
    validate_dimension(results_3d, "3D")
    validate_2d_csv(results_2d_csv, data_2d)

    total = len(data_2d["detail"]) + len(_load_results(results_3d)["detail"])
    if total != 80000:
        raise AssertionError(f"Expected 80,000 total runs, found {total}")
    print(f"Total validated runs: {total:,}")


if __name__ == "__main__":
    main()
