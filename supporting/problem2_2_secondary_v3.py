# -*- coding: utf-8 -*-
# =============================================================================
# AI 工具使用标注（《数维杯人工智能工具使用规定（2026 年修订）》第 7 条）
#   工具名称：OpenAI Codex
#   版本/型号：GPT-6.2 Sol
#   开发机构：OpenAI
#   版本发布日期：2026-11-17（OpenAI 官方发布日期）
#   使用日期：2026-11-20、2026-11-21
#   使用环节：数值交叉核对、代码编辑与调试、结果整理；论文正文引用见参考文献 [2]
#   人工核验：本队逐行复核并重跑，结果与论文正文一致；改动与核验记录见
#             《队员独立核验与改写记录》对应条目
# =============================================================================
"""Replay the two named Q2(2) schedules with geometry and timing checks."""
import json
import math
from pathlib import Path

import model_common as mc
from paper_baseline import load_paper_baseline
from problem2_2_v2b import ST, pack, replay_incumbent
from verify_q4_improvement import check_station, target_xyz

ROOT = Path(__file__).resolve().parent
ORDER = ("T1", "T2", "T3")
CANDIDATE = {
    "T1": ["V4", [81.5, 59.0], "V5", [74.0, 74.0]],
    "T2": ["V3", [4.0, 79.0], "V1", [11.5, 61.5]],
    "T3": ["V2", [69.0, 6.5], "V4", [59.0, 24.0]],
}


def angle(p, q, target):
    tx, ty, _ = target
    ax, ay = tx - p[0], ty - p[1]
    bx, by = tx - q[0], ty - q[1]
    return math.degrees(math.atan2(abs(ax*by - ay*bx), ax*bx + ay*by))


def check_straight_leg(origin, dest):
    # Test every interval of the segment partitioned by crossings of the
    # expanded building faces. A midpoint in the open rectangle is forbidden.
    for _, x0, x1, y0, y1, _ in mc.BUILDINGS:
        bounds = ((x0 - 1.5, x1 + 1.5), (y0 - 1.5, y1 + 1.5))
        d = [v - u for u, v in zip(origin, dest)]
        breaks = {0., 1.}
        for lo_hi, start, delta in zip(bounds, origin, d):
            if delta:
                breaks.update(t for edge in lo_hi if 0 < (t := (edge - start)/delta) < 1)
        cuts = sorted(breaks)
        for a, b in zip(cuts, cuts[1:]):
            t = (a+b)/2
            assert not all(lo < u+t*v < hi for (lo, hi), u, v in zip(bounds, origin, d))


def verify_independently(output):
    positions = {v: list(p) for v,p in mc.VEHICLES.items()}
    available = dict.fromkeys(positions, 0.)
    events = {v: [] for v in positions}
    starts, inspection = {}, {}
    for alert in output["order"]:
        v, p, w, q = output["schedule"][alert]
        target = target_xyz(mc.ALERTS[alert])
        gamma = angle(p, q, target)
        assert v != w and math.dist(p, q) >= 3 and 10 <= gamma <= 170
        inspection[alert] = dict(intersection_angle_deg=gamma, station_spacing_m=math.dist(p,q))
        legs = []
        for vehicle, position in ((v, p), (w, q)):
            check_station(position, target)
            origin = positions[vehicle]
            check_straight_leg(origin, position)
            x, y = target[0] - position[0], target[1] - position[1]
            az = abs(math.degrees(math.atan2(y, x)))
            el = abs(math.degrees(math.atan2(target[2]-2, math.hypot(x,y))))
            pointing = max(az,el)/30
            depart = available[vehicle]
            arrive = depart + math.dist(origin, position)/3
            ready = arrive + pointing
            legs.append((vehicle, position, depart, arrive, ready, pointing))
        starts[alert] = start = max(leg[4] for leg in legs)
        end = start + 5
        for vehicle, position, depart, arrive, ready, pointing in legs:
            events[vehicle].extend((("depart", depart), ("arrive", arrive), ("pointing_done", ready),
                                    ("obs_start", start), ("obs_end", end), ("reset", end)))
            positions[vehicle] = position
            available[vehicle] = end + pointing
    for vehicle, recovered in events.items():
        official = output["timelines"][vehicle]
        assert len(recovered) == len(official)
        for (event, t), actual in zip(recovered, official, strict=True):
            assert event == actual["event"] and math.isclose(t, actual["t"], abs_tol=1e-9)
    assert {key: round(val,6) for key,val in starts.items()} == output["starts"]
    assert round(max(starts.values()), 6) == output["makespan"]
    return inspection


def replay_named(schedule, order):
    indexed, replay_order, result = replay_incumbent(dict(schedule=schedule, order=order))
    return pack(indexed, result, replay_order)


def main():
    frozen, sha = load_paper_baseline()
    control = replay_named(frozen["schedule"], frozen["order"])
    assert control == frozen
    candidate = replay_named(CANDIDATE, ORDER)
    for entry in (control, candidate):
        entry["geometry_check"] = verify_independently(entry)
        # Compare and sum the precise event times before rounding for display.
        start_exact = {e["target"]: e["t"] for events in entry["timelines"].values()
                       for e in events if e["event"] == "obs_start"}
        entry["sum_start_times"] = sum(start_exact.values())
        entry["objective"] = [max(start_exact.values()), entry["sum_start_times"]]
    assert candidate["objective"] < control["objective"]
    assert candidate["objective"][0] == control["objective"][0]
    assert candidate["starts"] == dict(T1=12.709865, T2=18.958009, T3=36.934013)
    assert round(candidate["sum_start_times"], 6) == 68.601887
    assert round(control["sum_start_times"], 6) == 74.079344
    out = dict(frozen_sha256=sha, original_replayed=control, secondary_objective_candidate=candidate,
               primary_optimum_claim="best observed heuristic value",
               improvement_s=control["sum_start_times"] - candidate["sum_start_times"])
    (ROOT / "problem2_2_results_v3.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print("Frozen replay and independent candidate replay passed.")
    print(control["starts"], control["objective"])
    print(candidate["starts"], candidate["objective"], candidate["geometry_check"])
    print("T2 earlier by", out["improvement_s"], "s")


if __name__ == "__main__":
    main()
