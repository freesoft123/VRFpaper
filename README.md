# VRF-APF: Vector Repulsive-Force Planning for Escape from U-Shaped Enclosures

This repository contains the simulation code, input configurations, benchmark
results, and animation-generation script for the manuscript
*A Vector Repulsive-Force-Based Planning Method for Robot Escape from U-Shaped
Enclosures*.

The repository snapshot corresponds to the 28 December 2026 manuscript version.
It evaluates four baseline APF planners and the proposed VRF-APF planner in
known convex 2D and 3D enclosures with a single opening.

## Method Overview

VRF-APF constructs a repulsion-only local escape field from discrete obstacle
points sampled on the enclosure boundary. Each boundary point contributes a
direction-weighted vector repulsive force. When stagnation is detected over a
sliding window, the adjustment coefficient `lambda` is decreased stepwise to
change the direction of the resultant force near side walls and the opening.

The five compared planners are:

| Method | Description |
| --- | --- |
| SOPC-APF | Predictive-collision and virtual-target APF |
| DIT-APF | Dynamic parameters with tangential and inertia-inspired terms |
| RV-APF | Rotating-vector repulsive-force APF |
| SA-MAPF | Simulated-annealing APF with virtual-target and fuzzy corrections |
| VRF-APF | Proposed vector repulsive-force APF |

Two kinematic categories are evaluated:

- **Holonomic model:** the robot moves directly along the resultant-force direction.
- **Nonholonomic models:** the 2D simplified bicycle model and the 3D yaw-pitch
  nonholonomic model (3D-YPN).

## Scenarios

| Rectangular enclosure (2D) | Hexagonal enclosure (2D) |
| --- | --- |
| ![Rectangular 2D scenario](simulation_bicycle/outputs/scenario_figures/fig_rect_sim_scene.png) | ![Hexagonal 2D scenario](simulation_bicycle/outputs/scenario_figures/fig_hexagon_sim_scene.png) |

| Cuboid enclosure (3D) | Hexagonal-frustum enclosure (3D) |
| --- | --- |
| ![Cuboid 3D scenario](simulation_bicycle/outputs/scenario_figures/fig13_cuboid_3d_scene.png) | ![Hexagonal-frustum 3D scenario](simulation_bicycle/outputs/scenario_figures/fig14_hex_frustum_3d_scene.png) |

### Single-start escape animations at a 5 m opening

Each animation uses VRF-APF, a 5 m opening, and the first of the 100 randomized
start positions. The two panels compare the holonomic and nonholonomic models
for the same scenario and start position.

| Rectangular enclosure (2D) | Hexagonal enclosure (2D) |
| --- | --- |
| ![Rectangular 5 m escape animation](simulation_bicycle/outputs/escape_animations/rect_5m_holonomic_vs_bicycle.gif) | ![Hexagonal 5 m escape animation](simulation_bicycle/outputs/escape_animations/hex_5m_holonomic_vs_bicycle.gif) |

| Cuboid enclosure (3D) | Hexagonal-frustum enclosure (3D) |
| --- | --- |
| ![Cuboid 5 m escape animation](simulation_bicycle/outputs/escape_animations/cuboid_5m_holonomic_vs_3d_ypn.gif) | ![Hexagonal-frustum 5 m escape animation](simulation_bicycle/outputs/escape_animations/hex_frustum_5m_holonomic_vs_3d_ypn.gif) |

## Experimental Setup

- 100 randomized interior start positions per geometry.
- Five fixed exterior goal points per geometry.
- Opening widths of 3, 5, 8, and 10 m.
- Minimum required wall clearance of 0.5 m.
- Maximum of 3,000 planning iterations.
- Holonomic and nonholonomic kinematic models.
- 40,000 runs in 2D and 40,000 runs in 3D, for 80,000 runs in total.

The main VRF-APF parameters are:

```text
lambda_0 = 0.8
delta_lambda = 0.1
lambda_min = 0.3
W = 50 steps
tau = 0.1 m
F_th = 1e-12
```

Here, `W` is the stagnation-detection window, `tau` is the displacement
threshold over that window, and `F_th` is the force-norm threshold below which
the resultant force is treated as zero.

## Evaluation Metrics

1. **Safe-escape count:** runs that cross the opening while maintaining at least
   0.5 m clearance from every enclosure wall.
2. **Collision count:** runs whose minimum boundary clearance falls below 0.5 m.
3. **Opening-center deviation:** distance between the opening-crossing point and
   the opening center. The manuscript reports medians over successful escapes;
   each per-run record stores the raw `deviation`, and each aggregate record
   stores the corresponding group mean as `mean_deviation`.
4. **Iteration count:** number of planning steps required by a successful escape.
5. **Per-step computation time:** elapsed computation time divided by the number
   of simulation steps. Timing fields depend on the machine and are not expected
   to be bitwise reproducible.

## Selected Results

The archived data contain the following VRF-APF safe-escape counts:

| Scenario | Holonomic model | Nonholonomic model | Main failure modes |
| --- | ---: | ---: | --- |
| Rectangular enclosure (2D) | 2,000/2,000 | 1,995/2,000 | Five collision-free stagnations |
| Hexagonal enclosure (2D) | 2,000/2,000 | 1,990/2,000 | Ten collision events |
| Cuboid enclosure (3D) | 2,000/2,000 | 1,955/2,000 | 45 maximum-iteration terminations |
| Hexagonal-frustum enclosure (3D) | 1,500/2,000 | 1,500/2,000 | Zero-force stagnation or maximum-iteration termination at the 3 m opening |

## Repository Structure

```text
APF_Paper/
|-- README.md
|-- requirements.txt
`-- simulation_bicycle/
    |-- five_methods_goal_sim.py             # 2D five-method benchmark
    |-- three_d_five_methods_goal_sim.py     # 3D five-method benchmark
    |-- bicycle_2d.py                        # 2D kinematics and VRF-APF field
    |-- bicycle_2d_4methods.py               # 2D baseline implementations
    |-- sopc_apf.py                          # SOPC-APF and shared 2D utilities
    |-- ref9_method.py                       # Rotating-vector APF utilities
    |-- polygon_experiment.py                # Polygon-scene utilities
    |-- triangle_experiment.py               # Auxiliary polygon benchmark
    |-- triangle_adaptive_lambda.py          # Auxiliary adaptive benchmark
    |-- vector_repulsion.py                  # Auxiliary vector-repulsion core
    |-- env3d.py                             # 3D geometry interfaces
    |-- methods3d.py                         # 3D baseline force models
    |-- polyhedron_experiment.py             # Polyhedron utilities and starts
    |-- cuboid_square_opening.py             # Cuboid scene construction
    |-- make_readme_escape_animations.py     # README animation generator
    |-- validate_results.py                  # Result-schema and consistency checks
    |-- data/
    |   |-- mc_random100.json                # 2D rectangle starts
    |   `-- hexagon_results.json             # 2D hexagon starts and geometry
    `-- outputs/
        |-- polyhedron_results.json          # 3D start positions
        |-- scenario_figures/                # README scenario images
        |-- escape_animations/               # README GIFs
        |-- five_methods_goals_all_gaps/
        |   |-- five_methods_goals_results.json
        |   `-- five_methods_goals_results.csv
        `-- three_d_five_methods/
            `-- three_d_five_methods_results.json
```

## Environment and Installation

Python 3.9 or later is recommended; the archived results were generated under
Python 3.9.6. The benchmark uses POSIX `fork` multiprocessing.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Usage

### 2D benchmark

```bash
python simulation_bicycle/five_methods_goal_sim.py \
  --outdir simulation_bicycle/outputs/five_methods_goals_all_gaps
```

This writes the per-run and aggregate JSON, the aggregate CSV, and a formatted
comparison table in DOCX format.

### 3D benchmark

```bash
python simulation_bicycle/three_d_five_methods_goal_sim.py \
  --outdir simulation_bicycle/outputs/three_d_five_methods
```

### README animations

```bash
python simulation_bicycle/make_readme_escape_animations.py
```

### Result validation

```bash
python simulation_bicycle/validate_results.py
```

The validation checks the 40,000 per-run records in each dimension, the 400
aggregate rows in each dimension, the manuscript geometry and model labels,
aggregate consistency, and the 80,000-run total.

## Data

The primary archived files are:

- `simulation_bicycle/outputs/five_methods_goals_all_gaps/five_methods_goals_results.json`
- `simulation_bicycle/outputs/five_methods_goals_all_gaps/five_methods_goals_results.csv`
- `simulation_bicycle/outputs/three_d_five_methods/three_d_five_methods_results.json`

Each JSON file contains per-run records in `detail` and grouped statistics in
`summary`. Deterministic outcome fields (`escaped`, `collision`,
`safe_success`, `deviation`, `steps`, and `stop_reason`) reproduce on the same
inputs. Wall-clock timing fields (`elapsed`, `force_time`, and `per_step_ms`)
vary with hardware and system load.

If you use this method, code, or dataset, please cite the corresponding
manuscript.
