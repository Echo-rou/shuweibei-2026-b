# AI assistance disclosure (2026 ShuWei Cup AI rules, item 7)
# Tool: OpenAI Codex | Model: GPT-6.2 Sol | Developer: OpenAI
# Model release date: 2026-11-17 (OpenAI public announcement).
# Recorded usage dates for this manuscript: November 20–21 and 24, 2026.
# Assistance scope: comparing feasible local refinements for the five reuse structures in Section 12.
# Source: manuscript reference [2] and Appendix A (AI Tool Usage Record).

"""补漏：对「其它车辆分配结构」也做连续优化，确认 10.514559 是否真的是全局最优。

论文结构与备选结构：
  S1（论文）：V3 共用站服务 T1/T3；V5 配 T1；V1 配 T3；V2+V4 做 T2
  S2：V5 共用站服务 T1/T2；V3 配 T1；V2 配 T2；V1+V4 做 T3
  S3：V1 共用站服务 T2/T3；V4 配 T2；V3 配 T3；V2+V5 做 T1
  S4：V2 共用站服务 T2/T3；V4 配 T2；V1 配 T3；V3+V5 做 T1

每个结构都做连续坐标模式搜索，比较最终 makespan。
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

import model_common as mc
from model_common import ALERTS, target_xyz, R_VEH, SPEED

OUT = (Path(__file__).resolve().parent / "reproduced")
TG = {a: target_xyz(*ALERTS[a]) for a in ("T1", "T2", "T3")}
OBS = mc.OBS_DURATION
START = {"V1": np.array([15.0, 14.0]), "V2": np.array([88.0, 10.0]),
         "V3": np.array([14.0, 86.0]), "V4": np.array([88.0, 68.0]),
         "V5": np.array([50.0, 93.0])}


def aim(p, tgt):
    return mc.slew_time(0.0, 0.0, mc.bearing_deg(p, tgt), mc.elevation_deg(p, tgt))


def drive(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if not (mc.feasible_vehicle_point(a) and mc.feasible_vehicle_point(b)):
        return math.inf
    if not mc.path_free(a, b):
        return math.inf
    return float(np.linalg.norm(b - a) / SPEED)


def ok_pair(p, q, tgt):
    if not (mc.observable(np.asarray(p, float), tgt)[0]
            and mc.observable(np.asarray(q, float), tgt)[0]):
        return False
    if math.dist(p, q) < 2 * R_VEH - 1e-12:
        return False
    ang = mc.angle_diff(mc.bearing_deg(p, tgt), mc.bearing_deg(q, tgt))
    return mc.INTERSECTION_MIN_DEG - 1e-12 <= ang <= mc.INTERSECTION_MAX_DEG + 1e-12


def evaluate(st, struct):
    """struct: (order, reuse, first_alert_pair, second_alert_partner, third_pair)"""
    order, reuse, a1_partner, a2_partner, third = struct
    a1, a2, a3 = order
    pA = st["pA"]; q = st["q"]; r = st["r"]; s = st["s"]; t = st["t"]
    if not (ok_pair(pA, q, TG[a1]) and ok_pair(pA, r, TG[a2]) and ok_pair(s, t, TG[a3])):
        return math.inf, None
    t1 = max(drive(START[reuse], pA) + aim(pA, TG[a1]),
             drive(START[a1_partner], q) + aim(q, TG[a1]))
    ready = t1 + OBS + aim(pA, TG[a1]) + aim(pA, TG[a2])   # 复位(与瞄准同值) + 重新瞄准
    t2 = max(ready, drive(START[a2_partner], r) + aim(r, TG[a2]))
    t3 = max(drive(START[third[0]], s) + aim(s, TG[a3]),
             drive(START[third[1]], t) + aim(t, TG[a3]))
    if not all(math.isfinite(v) for v in (t1, t2, t3)):
        return math.inf, None
    return max(t1, t2, t3), dict(t1=t1, t2=t2, t3=t3)


def refine(st, struct, steps=(1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)):
    cur = {k: np.asarray(v, float).copy() for k, v in st.items()}
    best, _ = evaluate(cur, struct)
    if not math.isfinite(best):
        return best, cur
    keys = list(cur)
    for step in steps:
        moved = True
        rounds = 0
        while moved and rounds < 300:
            moved = False
            rounds += 1
            for k in keys:
                for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step),
                               (step, step), (step, -step), (-step, step), (-step, -step)):
                    trial = {kk: vv.copy() for kk, vv in cur.items()}
                    trial[k] = trial[k] + np.array([dx, dy])
                    val, _ = evaluate(trial, struct)
                    if val < best - 1e-15:
                        best = val
                        cur = trial
                        moved = True
                        break
    return best, cur


STRUCTS = {
    "S1 论文结构（V3 复用 T1→T3）": (("T1", "T3", "T2"), "V3", "V5", "V1", ("V2", "V4")),
    "S2 V5 复用 T1→T2": (("T1", "T2", "T3"), "V5", "V3", "V2", ("V1", "V4")),
    "S3 V1 复用 T2→T3": (("T2", "T3", "T1"), "V1", "V4", "V3", ("V2", "V5")),
    "S4 V2 复用 T2→T3": (("T2", "T3", "T1"), "V2", "V4", "V1", ("V3", "V5")),
    "S5 V3 复用 T1→T2": (("T1", "T2", "T3"), "V3", "V5", "V4", ("V1", "V2")),
}


def main():
    OUT.mkdir(exist_ok=True)
    frozen = json.loads(
        (Path(__file__).resolve().parent / "frozen_baseline_full_grid.json").read_bytes())
    sch = frozen["schedule"]
    # 统一初值：尽量贴近冻结解的五点
    init = dict(pA=np.array(sch["T1"][1], float),
                q=np.array(sch["T1"][3], float),
                r=np.array(sch["T3"][3], float),
                s=np.array(sch["T2"][1], float),
                t=np.array(sch["T2"][3], float))

    print("=== 各结构连续优化对比 ===")
    results = {}
    for name, struct in STRUCTS.items():
        v0, _ = evaluate(init, struct)
        v, cur = refine(init, struct)
        results[name] = dict(struct=struct, from_init=v0 if math.isfinite(v0) else None,
                             optimal=v if math.isfinite(v) else None,
                             stations={k: v.tolist() for k, v in cur.items()})
        tag = "可行" if math.isfinite(v) else "不可行"
        print(f"  {name}: 初值 {v0 if math.isfinite(v0) else float('inf'):.6f} "
              f"→ {v if math.isfinite(v) else float('inf'):.6f}  [{tag}]")

    feas = {k: v for k, v in results.items() if v["optimal"] is not None}
    if feas:
        best = min(feas.items(), key=lambda kv: kv[1]["optimal"])
        print(f"\n最优结构: {best[0]} → {best[1]['optimal']:.12f} s")
        print("站点:")
        for k, p in best[1]["stations"].items():
            print(f"  {k} = ({p[0]:.6f}, {p[1]:.6f})")

    (OUT / "continuous_multi_structure.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("\n已保存 continuous_multi_structure.json")


if __name__ == "__main__":
    main()
