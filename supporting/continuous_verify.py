# AI assistance disclosure (2026 ShuWei Cup AI rules, item 7)
# Tool: OpenAI Codex | Model: GPT-6.2 Sol | Developer: OpenAI
# Model release date: 2026-11-17 (OpenAI public announcement).
# Recorded usage dates for this manuscript: November 20–21 and 24, 2026.
# Assistance scope: checking continuous feasibility and multistart replay in Section 12.
# Source: manuscript reference [2] and Appendix A (AI Tool Usage Record).

"""验证连续优化结果的可行性与稳健性：
1) 独立复核所有约束（净空、视线、仰角、站对、行驶可达）；
2) 用多起点 + 更细步长确认不是局部陷阱；
3) 检查 t1/t2/t3 三项是否真的都 ≤ makespan。
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np

import continuous_refine as cr
from model_common import ALERTS, target_xyz, R_VEH
import model_common as mc

T = {"T1": target_xyz(*ALERTS["T1"]), "T2": target_xyz(*ALERTS["T2"]),
     "T3": target_xyz(*ALERTS["T3"])}

(Path(__file__).resolve().parent / "reproduced").mkdir(exist_ok=True)

res = json.loads((Path(__file__).resolve().parent / "reproduced" / "continuous_refined.json").read_text(encoding="utf-8"))
st = res["stations"]
pA = np.array(st["pA"]); q = np.array(st["q"]); r = np.array(st["r"])
s = np.array(st["s"]); t = np.array(st["t"])

print("=== 1. 独立约束复核 ===")
checks = [
    ("pA 对 T1 可观测", mc.observable(pA, T["T1"])),
    ("pA 对 T3 可观测", mc.observable(pA, T["T3"])),
    ("q  对 T1 可观测", mc.observable(q, T["T1"])),
    ("r  对 T3 可观测", mc.observable(r, T["T3"])),
    ("s  对 T2 可观测", mc.observable(s, T["T2"])),
    ("t  对 T2 可观测", mc.observable(t, T["T2"])),
]
ok_all = True
for name, (ok, why) in checks:
    print(f"  {'✓' if ok else '✗'} {name} ({why})")
    ok_all &= ok

for name, a, b, tgt in (("T1 站对 (pA,q)", pA, q, T["T1"]),
                        ("T3 站对 (pA,r)", pA, r, T["T3"]),
                        ("T2 站对 (s,t)", s, t, T["T2"])):
    ang = mc.angle_diff(mc.bearing_deg(a, tgt), mc.bearing_deg(b, tgt))
    sep = math.dist(a, b)
    good = (10 - 1e-9 <= ang <= 170 + 1e-9) and sep >= 2 * R_VEH - 1e-12
    print(f"  {'✓' if good else '✗'} {name}: 交会角 {ang:.6f}°，站距 {sep:.6f} m")
    ok_all &= good

legs = [("V3→pA", cr.START["V3"], pA), ("V5→q", cr.START["V5"], q),
        ("V1→r", cr.START["V1"], r), ("V2→s", cr.START["V2"], s),
        ("V4→t", cr.START["V4"], t)]
for name, a, b in legs:
    pf = mc.path_free(a, b)
    print(f"  {'✓' if pf else '✗'} {name} 直线可达")
    ok_all &= pf

val, det = cr.makespan(pA, q, r, s, t)
print(f"\n  重算 makespan = {val:.12f} s，分解 {det}")
print(f"  三项均不超过 makespan: "
      f"{max(det.values()) <= val + 1e-9}")
print(f"  与记录值一致: {abs(val - res['continuous_makespan']) < 1e-9}")
print(f"\n总体可行性: {'通过' if ok_all else '不通过'}")

print("\n=== 2. 多起点验证（避免局部最优）===")
starts = {
    "冻结解": (np.array([14., 91.5]), np.array([49., 94.]), np.array([14., 14.]),
              np.array([71.5, 1.5]), np.array([89., 71.5])),
    "上一轮解": (pA, q, r, s, t),
    "偏移解": (np.array([14., 91.5]), np.array([49., 93.]), np.array([15., 15.]),
              np.array([72., 2.]), np.array([88., 71.])),
    "另一侧": (np.array([14., 91.]), np.array([48., 94.]), np.array([14., 16.]),
              np.array([70., 3.]), np.array([90., 70.])),
}
best_overall = float("inf")
best_pt = None
for name, (a, b, c, d, e) in starts.items():
    v0, _ = cr.makespan(a, b, c, d, e)
    if not math.isfinite(v0):
        print(f"  {name}: 起点不可行")
        continue
    v, cur, _ = cr.refine(a, b, c, d, e, steps=(0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001))
    print(f"  {name}: {v0:.6f} → {v:.9f}")
    if v < best_overall:
        best_overall = v
        best_pt = cur

print(f"\n多起点最优: {best_overall:.12f} s")
if best_pt is not None:
    print("对应站点:")
    for nm, p in zip(("pA", "q", "r", "s", "t"), best_pt):
        print(f"  {nm} = ({p[0]:.6f}, {p[1]:.6f})")

out = dict(verified=bool(ok_all), makespan=val, detail=det,
           multi_start_best=best_overall,
           multi_start_stations=[p.tolist() for p in best_pt] if best_pt is not None else None,
           frozen_makespan=res["frozen_makespan"], improvement=res["frozen_makespan"] - best_overall)
((Path(__file__).resolve().parent / "reproduced") / "continuous_verified.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n已保存 continuous_verified.json")
