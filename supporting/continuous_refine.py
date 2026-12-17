# AI assistance disclosure (2026 ShuWei Cup AI rules, item 7)
# Tool: OpenAI Codex | Model: GPT-6.2 Sol | Developer: OpenAI
# Model release date: 2026-11-17 (OpenAI public announcement).
# Recorded usage dates for this manuscript: November 20–21 and 24, 2026.
# Assistance scope: implementing nominal continuous station refinement in Section 12.
# Source: manuscript reference [2] and Appendix A (AI Tool Usage Record).

"""第二问(2) 连续化研究（正确版）：识别「共用站点」并做联合连续优化。

关键发现：论文最优解中 V3 从 T1 站原地服务 T3，即 pA 是同一个点。
因此不能逐站独立搜索，必须把 pA 作为单一变量同时影响 t1 与 t2。

变量：
  pA : V3 的共用站（服务 T1 与 T3）
  q  : V5 在 T1 的站
  r  : V1 在 T3 的站
  s,t: V2、V4 在 T2 的站

时序：
  t1 = max( V3到pA行驶 + pA瞄T1 ,  V5到q行驶 + q瞄T1 )
  t2 = max( t1 + 5 + pA复位 + pA到r行驶 + r瞄T3 ,  V1到r行驶 + r瞄T3 )
  t3 = max( V2到s行驶 + s瞄T2 ,  V4到t行驶 + t瞄T2 )
  makespan = max(t1, t2, t3)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import model_common as mc
from model_common import ALERTS, target_xyz, R_VEH, SPEED

OUT = (Path(__file__).resolve().parent / "reproduced")
T1, T2, T3 = (target_xyz(*ALERTS[a]) for a in ("T1", "T2", "T3"))
OBS = mc.OBS_DURATION
START = {"V1": np.array([15.0, 14.0]), "V2": np.array([88.0, 10.0]),
         "V3": np.array([14.0, 86.0]), "V4": np.array([88.0, 68.0]),
         "V5": np.array([50.0, 93.0])}


def aim(p, tgt):
    """从正东水平姿态瞄准目标所需时间。"""
    return mc.slew_time(0.0, 0.0, mc.bearing_deg(p, tgt), mc.elevation_deg(p, tgt))


def reset(p, tgt):
    """从瞄准目标复位到正东水平姿态所需时间（同值）。"""
    return aim(p, tgt)


def drive(a, b):
    """直线行驶时间；不可达返回 inf。"""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if not (mc.feasible_vehicle_point(a) and mc.feasible_vehicle_point(b)):
        return math.inf
    if not mc.path_free(a, b):
        return math.inf
    return float(np.linalg.norm(b - a) / SPEED)


def ok_station(p, tgt):
    return mc.observable(np.asarray(p, float), tgt)[0]


def ok_pair(p, q, tgt):
    if not (ok_station(p, tgt) and ok_station(q, tgt)):
        return False
    if math.dist(p, q) < 2 * R_VEH - 1e-12:
        return False
    ang = mc.angle_diff(mc.bearing_deg(p, tgt), mc.bearing_deg(q, tgt))
    return mc.INTERSECTION_MIN_DEG - 1e-12 <= ang <= mc.INTERSECTION_MAX_DEG + 1e-12


def makespan(pA, q, rv1, s, t):
    """论文结构：V3 用 pA 原地服务 T1 与 T3；V1 在 rv1 服务 T3。

    · T1 站对 = (pA, q)，V3 与 V5
    · T3 站对 = (pA, rv1)，V3 与 V1；V3 观测 T1 结束后原地重新瞄准 T3
    · T2 站对 = (s, t)，V2 与 V4
    """
    if not (ok_pair(pA, q, T1) and ok_pair(pA, rv1, T3) and ok_pair(s, t, T2)):
        return math.inf, None
    t1 = max(drive(START["V3"], pA) + aim(pA, T1), drive(START["V5"], q) + aim(q, T1))
    # V3 原地复用：观测 T1 结束 → 云台复位到正东 → 原地(零行驶) → 重新瞄准 T3
    ready_v3_t3 = t1 + OBS + reset(pA, T1) + aim(pA, T3)
    t2 = max(ready_v3_t3, drive(START["V1"], rv1) + aim(rv1, T3))
    t3 = max(drive(START["V2"], s) + aim(s, T2), drive(START["V4"], t) + aim(t, T2))
    if not all(math.isfinite(v) for v in (t1, t2, t3)):
        return math.inf, None
    return max(t1, t2, t3), dict(t1=t1, t2=t2, t3=t3)


def refine(pA, q, r, s, t, steps=(1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)):
    v0, d0 = makespan(pA, q, r, s, t)
    best = v0
    cur = [np.asarray(x, float).copy() for x in (pA, q, r, s, t)]
    print(f"  起始 makespan = {best:.12f}")
    for step in steps:
        moved = True
        rounds = 0
        while moved and rounds < 400:
            moved = False
            rounds += 1
            for i in range(5):
                for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step),
                               (step, step), (step, -step), (-step, step), (-step, -step)):
                    trial = [x.copy() for x in cur]
                    trial[i] = trial[i] + np.array([dx, dy])
                    val, _ = makespan(*trial)
                    if val < best - 1e-15:
                        best = val
                        cur = trial
                        moved = True
                        break
        print(f"  步长 {step:<6}: makespan = {best:.12f}", flush=True)
    return best, cur, d0


def main():
    OUT.mkdir(exist_ok=True)
    frozen = json.loads(
        (Path(__file__).resolve().parent / "frozen_baseline_full_grid.json").read_bytes())
    sch = frozen["schedule"]
    # 冻结排程格式：[车1, [x,y], 车2, [x,y]]
    pA = np.array(sch["T1"][1], float)   # V3 在 T1 的站（也是 T3 的共用站）
    q = np.array(sch["T1"][3], float)    # V5 在 T1 的站
    r = np.array(sch["T3"][3], float)    # V1 在 T3 的站
    s = np.array(sch["T2"][1], float)    # V2 在 T2 的站
    t = np.array(sch["T2"][3], float)    # V4 在 T2 的站
    assert np.allclose(np.array(sch["T3"][1], float), pA), \
        ("T3 的 V3 站应与 pA 同点", sch["T3"], pA.tolist())

    print("=== 论文冻结解（2.5 m 网格）===")
    v0, d0 = makespan(pA, q, r, s, t)
    print(f"  makespan = {v0:.12f} s，分解 {d0}")
    print(f"  pA={pA} q={q} r={r} s={s} t={t}")
    print(f"  pA 与 r 是否同点：{np.array_equal(pA, r)}")

    print("\n=== 连续局部优化 ===")
    best, cur, _ = refine(pA, q, r, s, t)
    pA2, q2, r2, s2, t2v = cur
    val, det = makespan(pA2, q2, r2, s2, t2v)
    print(f"\n连续最优 makespan = {val:.12f} s，分解 {det}")
    print(f"相对冻结解改进 = {v0 - val:.12f} s（{100*(v0-val)/v0:.4f}%）")
    print("\n优化后站点：")
    for name, p in (("V3共用站 pA", pA2), ("V5 T1站 q", q2), ("V1 T3站 r", r2),
                    ("V2 T2站 s", s2), ("V4 T2站 t", t2v)):
        print(f"  {name:14s} ({p[0]:.6f}, {p[1]:.6f})")

    out = dict(frozen_makespan=v0, continuous_makespan=val, improvement=v0 - val,
               rel_improvement=100 * (v0 - val) / v0,
               detail=det,
               stations=dict(pA=pA2.tolist(), q=q2.tolist(), r=r2.tolist(),
                             s=s2.tolist(), t=t2v.tolist()))
    (OUT / "continuous_refined.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已保存 continuous_refined.json")


if __name__ == "__main__":
    main()
