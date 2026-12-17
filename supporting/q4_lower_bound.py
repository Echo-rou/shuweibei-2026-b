# AI assistance disclosure (2026 ShuWei Cup AI rules, item 7)
# Tool: OpenAI Codex | Model: GPT-6.2 Sol | Developer: OpenAI
# Model release date: 2026-11-17 (OpenAI public announcement).
# Recorded usage dates for this manuscript: November 20–21 and 24, 2026.
# Assistance scope: implementing and checking the continuous travel-budget relaxation in Section 26.
# Source: manuscript reference [2] and Appendix A (AI Tool Usage Record).

"""Recovery-state lower bound for continuous station coordinates.

The relaxation retains two surviving vehicles, their initial availability, the
travel speed, the elevation-imposed range and minimum station separation.
It drops obstacles, pointing time, intersection angle and contention.
"""
from itertools import combinations
import json
import math
from pathlib import Path
import statistics
import sys

import model_common as mc
import problem4 as q4
from q4_random_stats import make_scenario, sample_scenarios

OUT = Path(__file__).resolve().parent / "reproduced"


def pair_bound(first, second, release, min_range, target):
    """Earliest time consistent with individual and total travel budgets."""
    t1 = max(release, first.available_at)
    t2 = max(release, second.available_at)
    travel1 = max(0.0, min_range - math.dist(first.pos, target[:2]))
    travel2 = max(0.0, min_range - math.dist(second.pos, target[:2]))
    separation = max(0.0, 2 * mc.R_VEH - q4.EPS - math.dist(first.pos, second.pos))
    total = max(separation, travel1 + travel2)
    return max(t1 + travel1 / mc.SPEED,
               t2 + travel2 / mc.SPEED,
               (t1 + t2 + total / mc.SPEED) / 2)


def scenario_bound(scenario):
    targets = dict(q4.TARGETS)
    if scenario.theta is not None:
        targets["N"] = q4.new_target_xyz(scenario.theta, scenario.radius)
    prefix, states = q4.replay_until(scenario)
    preserved = q4.starts_from_events(prefix, targets)
    states = [state for name, state in states.items() if name != scenario.fail_vehicle]
    candidates = list(combinations(states, 2))
    bounds = {}
    for alert, target in targets.items():
        if alert in preserved:
            continue
        minimum = max(0.0, (float(target[2]) - mc.H_CAM) / math.tan(math.radians(mc.ELEV_MAX)))
        bounds[alert] = min(pair_bound(a, b, scenario.t_rec, minimum, target)
                            for a, b in candidates)
    return max([0.0, *preserved.values(), *bounds.values()]), bounds


def main():
    benchmark = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "q4_restricted_gap.json"
    experiment = json.loads(benchmark.read_text(encoding="utf-8"))
    rows = experiment["rows"]
    if not rows or len(rows) != experiment["n"]:
        raise ValueError("The benchmark result has missing rows")
    samples = sample_scenarios(len(rows), experiment["seed"])
    verified = []
    for sample, baseline in zip(samples, rows):
        if (sample["idx"], sample["t_rec"], sample["fail"]) != (
                baseline["idx"], baseline["t_rec"], baseline["fail"]):
            raise ValueError(f"Benchmark scenario mismatch at index {sample['idx']}")
        if baseline["online"] >= q4.WINDOW:
            raise ValueError(f"Scenario {sample['idx']} has no fully completed online schedule")
        lower, tasks = scenario_bound(make_scenario(sample))
        if set(tasks) != set(baseline["pending"]):
            raise ValueError(f"Pending-alert mismatch at index {sample['idx']}")
        gap = baseline["online"] - lower
        if gap < -1e-6:
            raise ValueError(f"Negative certified gap at index {sample['idx']}: {gap}")
        verified.append(dict(idx=sample["idx"], online=baseline["online"], lb=lower,
                             gap=max(0.0, gap), per_alert=tasks))
    gaps = [x["gap"] for x in verified]
    result = dict(
        seed=experiment["seed"], n=len(verified),
        mean_online=statistics.mean(x["online"] for x in verified),
        mean_lower_bound=statistics.mean(x["lb"] for x in verified),
        mean_gap=statistics.mean(gaps), median_gap=statistics.median(gaps),
        min_gap=min(gaps), max_gap=max(gaps),
        gap_at_most_2s=sum(x <= 2 for x in gaps), gap_at_most_5s=sum(x <= 5 for x in gaps),
        rows=verified)
    OUT.mkdir(exist_ok=True)
    (OUT/"q4_certified_lower_bound.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print({k: v for k, v in result.items() if k != "rows"})


if __name__ == "__main__":
    main()

