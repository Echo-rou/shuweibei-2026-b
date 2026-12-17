# AI assistance disclosure (2026 ShuWei Cup AI rules, item 7)
# Tool: OpenAI Codex | Model: GPT-6.2 Sol | Developer: OpenAI
# Model release date: 2026-11-17 (OpenAI public announcement).
# Recorded usage dates for this manuscript: November 20–21 and 24, 2026.
# Assistance scope: replaying the 2.5 m and 1.25 m grid searches in Section 12.
# Source: manuscript reference [2] and Appendix A (AI Tool Usage Record).

"""第二问(2) 站点网格加密研究（修正版）。

逻辑：
  · 站点网格由 step 决定；复用车辆在 a1 的站 -> a2 的站需要转场。
  · 枚举 6 种告警次序 × 5 种复用车辆 × 12 种配对，对每个结构求最优站组合。
  · 目标：最小化三条告警中的最晚启动（makespan）。
  · 输出 2.5 m 与 1.25 m 两种网格的最优值，量化离散化代价。
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np

import model_common as mc
from model_common import VEHICLES, ALERTS, target_xyz, R_VEH, SPEED

OUT = (Path(__file__).resolve().parent / "reproduced")
TASKS = ("T1", "T2", "T3")
VORDER = tuple(VEHICLES)
TARGETS = {a: target_xyz(*ALERTS[a]) for a in TASKS}
OBS = mc.OBS_DURATION


def build_stations(step):
    grid, home = {}, {}
    g = np.arange(R_VEH, 100.0, step)
    for a in TASKS:
        tgt = TARGETS[a]
        pts, sl = [], []
        for x in g:
            for y in g:
                p = np.array([x, y], float)
                if mc.observable(p, tgt)[0]:
                    pts.append(p)
                    sl.append(mc.slew_time(mc.bearing_deg(p, tgt), mc.elevation_deg(p, tgt), 0.0, 0.0))
        pts = np.array(pts) if pts else np.zeros((0, 2))
        grid[a] = pts
        home[a] = np.array(sl)
        print(f"  step={step}: {a} 可观测站 {len(pts)}", flush=True)
    return grid, home


def travel_matrix(start, pts):
    """单车起点到一组站点的行驶时间；不可直线直达记为 inf。"""
    pts = np.asarray(pts, float)
    dx = pts[:, 0] - start[0]
    dy = pts[:, 1] - start[1]
    dist = np.hypot(dx, dy) / SPEED
    blocked = np.zeros(len(pts), dtype=bool)
    for _, x1, x2, y1, y2, _ in mc.BUILDINGS:
        lo = np.array([x1 - R_VEH, y1 - R_VEH])
        hi = np.array([x2 + R_VEH, y2 + R_VEH])
        t0 = np.zeros(len(pts))
        t1 = np.ones(len(pts))
        ok = np.ones(len(pts), dtype=bool)
        for k in range(2):
            s = start[k]
            d = (dx, dy)[k]
            flat = np.abs(d) < 1e-12
            safe = np.where(flat, 1.0, d)
            ta = (lo[k] - s) / safe
            tb = (hi[k] - s) / safe
            tmin = np.where(flat, -np.inf, np.minimum(ta, tb))
            tmax = np.where(flat, np.inf, np.maximum(ta, tb))
            outside = flat & ((s < lo[k] - 1e-12) | (s > hi[k] + 1e-12))
            ok &= ~outside
            t0 = np.maximum(t0, tmin)
            t1 = np.minimum(t1, tmax)
        blocked |= ok & (t0 < t1 - 1e-13)
    return np.where(blocked, np.inf, dist)


def pair_ok(pts, a):
    tgt = TARGETS[a]
    sep = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
    brg = np.degrees(np.arctan2(tgt[1] - pts[:, 1], tgt[0] - pts[:, 0]))
    ang = np.abs((brg[:, None] - brg[None, :] + 180) % 360 - 180)
    return ((sep >= 2 * R_VEH - 1e-12)
            & (ang >= mc.INTERSECTION_MIN_DEG - 1e-12)
            & (ang <= mc.INTERSECTION_MAX_DEG + 1e-12))


def prepare(step):
    grid, home = build_stations(step)
    starts = {v: np.asarray(VEHICLES[v], float) for v in VORDER}
    # 每车到每告警每站的行驶时间
    dur = {(v, a): travel_matrix(starts[v], grid[a]) for v in VORDER for a in TASKS}
    # 首站就绪（行驶 + 从正东水平姿态瞄准）
    ready = {(v, a): dur[(v, a)] + home[a] for v in VORDER for a in TASKS}
    ok = {a: pair_ok(grid[a], a) for a in TASKS}
    return dict(step=step, grid=grid, home=home, ready=ready, ok=ok)


def search(problem):
    grid, home, ready, feasible_pair = (
        problem[key] for key in ("grid", "home", "ready", "ok")
    )
    # For each station of the first vehicle, find its partner's best valid ready time.
    partner_ready = {}
    for alert in TASKS:
        mask = feasible_pair[alert]
        for vehicle in VORDER:
            partner_ready[alert, vehicle] = np.min(
                np.where(mask, ready[vehicle, alert][None, :], np.inf), axis=1)
    best_time, best_structure = float("inf"), None
    for order in itertools.permutations(TASKS):
        first, second, independent = order
        p, q = grid[first], grid[second]
        # Build one Euclidean transfer matrix at a time. Each is a relaxation
        # of obstacle-aware travel and is shared across all pair assignments.
        transfer = np.hypot(q[None, :, 0] - p[:, None, 0],
                            q[None, :, 1] - p[:, None, 1]) / SPEED
        for reuse in VORDER:
            others = [v for v in VORDER if v != reuse]
            for partner in others:
                first_ready = np.maximum(ready[reuse, first], partner_ready[first, partner])
                first_start = float(first_ready.min())
                if not math.isfinite(first_start):
                    continue
                depart = first_ready + home[first] + OBS
                arrival = (depart[:, None] + transfer).min(axis=0) + home[second]
                for next_partner in (v for v in others if v != partner):
                    x, y = [v for v in others if v not in (partner, next_partner)]
                    second_start = float(np.maximum(
                        arrival, partner_ready[second, next_partner]).min())
                    independent_start = float(np.maximum(
                        ready[x, independent], partner_ready[independent, y]).min())
                    latest = max(first_start, second_start, independent_start)
                    if latest < best_time:
                        best_time = latest
                        best_structure = dict(order=order, reuse=reuse,
                                              pair12=(partner, next_partner), pair3=(x, y),
                                              detail=dict(t1=first_start, t2=second_start,
                                                          t3=independent_start))
        del transfer
    return best_time, best_structure


def main():
    OUT.mkdir(exist_ok=True)
    import sys
    steps = tuple(float(s) for s in sys.argv[1:]) or (2.5, 1.25)
    report = {}
    for step in steps:
        print(f"\n--- 步长 {step} m ---", flush=True)
        p = prepare(step)
        val, struct = search(p)
        report[str(step)] = dict(step=step, makespan=val, structure=struct,
                                 sizes={a: int(len(p["grid"][a])) for a in TASKS})
        print(f"  最优 makespan = {val:.12f} s")
        print(f"  结构 = {struct}")

    if 2.5 in steps and 1.25 in steps:
        v25 = report["2.5"]["makespan"]
        v125 = report["1.25"]["makespan"]
        report["improvement"] = v25 - v125
        print("\n=== 结论 ===")
        print(f"2.5 m 网格 : {v25:.12f} s")
        print(f"1.25 m 网格: {v125:.12f} s")
        print(f"加密收益    : {v25 - v125:.12f} s")

    name = "continuous_grid_study.json" if len(steps) > 1 else f"continuous_{steps[0]}.json"
    (OUT / name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已保存 {name}")


if __name__ == "__main__":
    main()
