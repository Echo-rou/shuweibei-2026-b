# AI assistance disclosure (2026 ShuWei Cup AI rules, item 7)
# Tool: OpenAI Codex | Model: GPT-6.2 Sol | Developer: OpenAI
# Model release date: 2026-11-17 (OpenAI public announcement).
# Recorded usage dates for this manuscript: November 20–21 and 24, 2026.
# Assistance scope: checking reproduced values, station witnesses, and comparisons in Section 27.
# Source: manuscript reference [2] and Appendix A (AI Tool Usage Record).

"""Verify the manuscript's numerical claims against the reproduced outputs."""
from pathlib import Path
import json
import math
import sys

import numpy as np

import continuous_refine as nominal
import model_common as model

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "reproduced"
REFERENCE = ROOT / "reference_results"


def load(directory, filename):
    return json.loads((directory / filename).read_text(encoding="utf-8"))


def require(test, detail):
    if not test:
        raise ValueError(detail)


def compare(actual, expected, key):
    if isinstance(expected, dict):
        for name, value in expected.items():
            compare(actual[name], value, f"{key}.{name}")
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f"{key}: different lengths")
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f"{key}[{i}]")
    elif type(expected) is float:
        require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9),
                f"{key}: expected {expected}, found {actual}")
    else:
        require(actual == expected, f"{key}: expected {expected}, found {actual}")


def replay_witness(witness, step):
    positions = {v: np.asarray(p, float) for v, p in model.VEHICLES.items()}
    available = dict.fromkeys(positions, 0.0)
    starts = {}
    for alert in ("T1", "T3", "T2"):
        target = model.target_xyz(*model.ALERTS[alert])
        stations = np.asarray(witness["stations"][alert], float)
        vehicles = witness["vehicles"][alert]
        grid_ids = (stations - model.R_VEH) / step
        require(np.allclose(grid_ids, np.rint(grid_ids)), f"{alert} off grid")
        require(nominal.ok_pair(*stations, target), f"{alert} invalid station pair")
        ready = []
        for v, p in zip(vehicles, stations):
            duration = nominal.drive(positions[v], p)
            require(math.isfinite(duration), f"{alert}: {v} invalid path")
            ready.append(available[v] + duration + nominal.aim(p, target))
        starts[alert] = max(ready)
        for v, p in zip(vehicles, stations):
            positions[v] = p
            available[v] = starts[alert] + model.OBS_DURATION + nominal.reset(p, target)
    return max(starts.values())


def main(results):
    for name in ("continuous_grid_study", "continuous_refined", "continuous_verified",
                 "continuous_multi_structure", "q4_random_sampling",
                 "q4_random_30_20261123", "q4_restricted_gap", "q4_certified_lower_bound"):
        filename = name + ".json"
        compare(load(results, filename), load(REFERENCE, filename), name)
    fresh = load(results, "continuous_grid_study.json")
    for step, witness in load(REFERENCE, "grid_witnesses.json").items():
        compare(replay_witness(witness, float(step)), fresh[step]["makespan"], f"grid {step}")
    delta = [row for row in load(results, "sensitivity_true.json")["rows"]]
    compare([round(x["lo"], 4) for x in delta], [1.2459, -.3008, 1.0004, -.3206, 0.0],
            "negative perturbation or lower endpoint")
    compare([round(x["hi"], 4) for x in delta], [-.3056, 1.0000, -.6670, 0.0, .9804],
            "positive perturbation or upper endpoint")
    print("Verified grid witnesses, continuous refinement, sensitivity, both random samples,"
          " restricted benchmark and continuous lower bound.")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS)
