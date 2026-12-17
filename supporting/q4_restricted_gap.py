# AI assistance disclosure (2026 ShuWei Cup AI rules, item 7)
# Tool: OpenAI Codex | Model: GPT-6.2 Sol | Developer: OpenAI
# Model release date: 2026-11-17 (OpenAI public announcement).
# Recorded usage dates for this manuscript: November 20–21 and 24, 2026.
# Assistance scope: running the restricted-search comparison in Section 26.
# Source: manuscript reference [2] and Appendix A (AI Tool Usage Record).

"""第四问创新点 B（终版，修正候选集遗漏）。

上一版的 bug：候选集只取前 250 个站点，但车辆在 t_rec 时刻可能**已经站在**
某个合法观测站上（行驶时间 = 0）。若该站点不在候选集里，就会把下界算慢，
导致 LB > online（负 gap）。

修正：候选集 = 前 N 个候选 ∪ {车辆当前位置（若本身可观测）}。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

import problem4 as q4  # noqa: E402
import model_common as mc  # noqa: E402

WORK = (Path(__file__).resolve().parent / "reproduced")
import q4_random_stats as rs  # noqa: E402

OUT = WORK


def aim(p, tgt):
    return mc.slew_time(0.0, 0.0, mc.bearing_deg(p, tgt), mc.elevation_deg(p, tgt))


def earliest_single(alert, target, cand_pts, states, release, extra_here=True):
    """单告警独立最早启动：两车从 t_rec 真实位置出发。"""
    pts = [np.asarray(p, float) for p in cand_pts]
    if extra_here:
        for st in states.values():
            p = np.asarray(st["pos"], float)
            if mc.observable(p, target)[0]:
                pts.append(p)
    if len(pts) < 2:
        return math.inf
    pts = np.array(pts)

    ready = []
    for v, st in states.items():
        row = []
        for p in pts:
            if not mc.observable(p, target)[0]:
                continue
            t = q4.travel(st["pos"], p)
            if math.isfinite(t):
                row.append((max(st["t"], release) + t + aim(p, target), p))
        row.sort(key=lambda x: x[0])
        ready.append((v, row[:10]))
    best = math.inf
    for i in range(len(ready)):
        for j in range(i + 1, len(ready)):
            for t1, p1 in ready[i][1]:
                for t2, p2 in ready[j][1]:
                    if math.dist(p1, p2) < 2 * mc.R_VEH:
                        continue
                    ang = mc.angle_diff(mc.bearing_deg(p1, target), mc.bearing_deg(p2, target))
                    if not (mc.INTERSECTION_MIN_DEG <= ang <= mc.INTERSECTION_MAX_DEG):
                        continue
                    best = min(best, max(t1, t2))
    return best


def main():
    OUT.mkdir(exist_ok=True)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261123
    samples = rs.sample_scenarios(n, seed)

    cache, scache = {}, {}
    rows = []
    for i, smp in enumerate(samples):
        sc = rs.make_scenario(smp)
        try:
            row = q4.simulate_scenario(sc, cache, 400, (0,))
            from q4_enhanced_retention import evaluate_alternative
            enh, _ = evaluate_alternative(row, sc, scache)
            row["enhanced"] = enh
        except Exception as exc:
            print(f"  [{i}] 跳过 {type(exc).__name__}")
            continue

        targets = dict(q4.TARGETS)
        cand = dict(q4.BASE_CANDIDATES)
        if sc.theta is not None:
            targets["N"] = q4.new_target_xyz(sc.theta, sc.radius)
            cand["N"] = q4.make_candidates(targets["N"])

        states = {}
        for v, rec in row["recovery_states"].items():
            states[v] = dict(pos=np.asarray(rec["pos"], float),
                             t=float(rec.get("available_at") or sc.t_rec))
        if not states:
            continue

        pending = list(row["pending"])
        per = {}
        lb = q4.FROZEN_STARTS["T1"] if "T1" not in pending else 0.0
        for a in pending:
            v = earliest_single(a, targets[a], cand[a], states, sc.t_rec)
            per[a] = v
            if math.isfinite(v):
                lb = max(lb, v)
        if not math.isfinite(lb):
            continue

        online = row["reschedule"]["t_last"]
        rows.append(dict(idx=smp["idx"], online=online, lb=lb, gap=online - lb,
                         pending=pending, per_alert=per, has_new=smp["has_new"],
                         t_rec=sc.t_rec, fail=sc.fail_vehicle,
                         alerts=len(targets), vehicles=len(states)))
        flag = "  ← 负值" if online - lb < -1e-6 else ""
        print(f"R{smp['idx']:04d} 待办{len(pending)} online={online:9.6f} "
              f"LB={lb:9.6f} gap={online-lb:8.4f}{flag}", flush=True)
        if (i + 1) % 10 == 0:
            print(f"  进度 {i+1}/{n}", flush=True)

    fin = [r for r in rows if math.isfinite(r["lb"])]
    neg = [r for r in fin if r["gap"] < -1e-6]
    good = [r for r in fin if r["gap"] >= -1e-6]
    print(f"\n=== 汇总（{len(fin)} 场景，负 gap {len(neg)} 个）===")
    if good:
        g = [r["gap"] for r in good]
        print(f"有效 {len(good)} 个：online 平均 {np.mean([r['online'] for r in good]):.6f}，"
              f"LB 平均 {np.mean([r['lb'] for r in good]):.6f}")
        print(f"gap 平均 {np.mean(g):.6f} s，中位 {np.median(g):.6f} s，"
              f"范围 [{min(g):.6f}, {max(g):.6f}]")
        for thr in (0.5, 1.0, 2.0, 5.0):
            print(f"  gap ≤ {thr} s：{sum(1 for x in g if x <= thr)}/{len(g)}")
    if neg:
        print(f"仍为负值的场景：{[r['idx'] for r in neg]}")

    (OUT / "q4_restricted_gap.json").write_text(
        json.dumps(dict(seed=seed, n=len(rows), n_valid=len(good), n_negative=len(neg),
                        rows=rows), ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已保存 q4_restricted_gap.json")


if __name__ == "__main__":
    main()
