# AI assistance disclosure (2026 ShuWei Cup AI rules, item 7)
# Tool: OpenAI Codex | Model: GPT-6.2 Sol | Developer: OpenAI
# Model release date: 2026-11-17 (OpenAI public announcement).
# Recorded usage dates for this manuscript: November 20–21 and 24, 2026.
# Assistance scope: recomputing frozen-schedule sensitivity in Section 14.
# Source: manuscript reference [2] and Appendix A (AI Tool Usage Record).

"""真实计算灵敏度：逐参数扰动 ±20%，用实际时序模型重解 makespan。

不可走捷径——每个扰动值都必须由模型算出，不能估计。

模型（与第 9 节一致）：
  就绪 = 出发 + 行驶 + max(|Δ方位|,|Δ俯仰|)/云台角速度
  启动 = max(两车就绪)
  下次可用 = 启动 + 观测时长 + 复位
  目标 = max(三告警启动)
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

import model_common as mc
from model_common import ALERTS, target_xyz, VEHICLES

WORK = (Path(__file__).resolve().parent / "reproduced")

# 冻结解（第 11 节）：站对与车辆
FROZEN = {
    "T1": ("V3", (14.0, 91.5), "V5", (49.0, 94.0)),
    "T2": ("V2", (71.5, 1.5), "V4", (89.0, 71.5)),
    "T3": ("V3", (14.0, 91.5), "V1", (14.0, 14.0)),
}
ORDER = ["T1", "T3", "T2"]      # 冻结解的告警次序


def aim(p, tgt, rate):
    az = mc.bearing_deg(p, tgt)
    el = mc.elevation_deg(p, tgt)
    return max(abs(az), abs(el)) / rate


def make_span(p, tgt, rate):
    """从目标方向复位到正东水平姿态的耗时（与瞄准同值）。"""
    return aim(p, tgt, rate)


def travel(a, b, speed):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if not mc.path_free(a, b):
        return math.inf
    return float(np.linalg.norm(b - a) / speed)


def makespan(speed=3.0, obs=5.0, rate=30.0, schedule=None, order=None):
    """按给定参数与站对，重放完整时序，返回 (makespan, 各告警启动)。"""
    sched = schedule or FROZEN
    seq = order or ORDER
    targets = {a: target_xyz(*ALERTS[a]) for a in ALERTS}
    state = {v: dict(pos=np.asarray(p, float), t=0.0) for v, p in VEHICLES.items()}
    starts = {}
    for a in seq:
        v1, p1, v2, p2 = sched[a]
        p1 = np.asarray(p1, float)
        p2 = np.asarray(p2, float)
        ready = []
        for v, p in ((v1, p1), (v2, p2)):
            st = state[v]
            tt = travel(st["pos"], p, speed)
            if not math.isfinite(tt):
                return math.inf, {}
            arr = st["t"] + tt
            ready.append(arr + aim(p, targets[a], rate))
        start = max(ready)
        starts[a] = start
        for v, p in ((v1, p1), (v2, p2)):
            state[v] = dict(pos=p.copy(),
                            t=start + obs + make_span(p, targets[a], rate))
    return max(starts.values()), starts


def main():
    WORK.mkdir(exist_ok=True)
    base, base_starts = makespan()
    print(f"基准 makespan = {base:.9f} s（应为 10.835120）")
    print(f"  各告警启动: { {k: round(v,6) for k,v in base_starts.items()} }")

    cases = [
        ("车速", "speed", 3.0),
        ("观测时长", "obs", 5.0),
        ("云台角速度", "rate", 30.0),
    ]
    rows = []
    for name, key, nominal in cases:
        vals = {}
        for sign, factor in (("-20%", 0.8), ("+20%", 1.2)):
            kw = {key: nominal * factor}
            v, _ = makespan(**kw)
            vals[sign] = v - base
            print(f"  {name} {sign}: {v:.6f} s，Δ = {v-base:+.6f} s")
        rows.append((name, vals["-20%"], vals["+20%"]))

    # 站点位置：用连续优化解替换（真实结果，非估计）
    cont = json.loads((WORK / "continuous_refined.json").read_text(encoding="utf-8"))
    st = cont["stations"]
    opt_sched = {
        "T1": ("V3", tuple(st["pA"]), "V5", tuple(st["q"])),
        "T2": ("V2", tuple(st["s"]), "V4", tuple(st["t"])),
        "T3": ("V3", tuple(st["pA"]), "V1", tuple(st["r"])),
    }
    v_opt, _ = makespan(schedule=opt_sched)
    print(f"  站点连续优化: {v_opt:.6f} s，Δ = {v_opt-base:+.6f} s")
    rows.append(("站点连续优化", v_opt - base, 0.0))

    # 告警次序：枚举 6 种，取最好与最差（真实计算）
    seq_vals = []
    for seq in itertools.permutations(["T1", "T2", "T3"]):
        v, _ = makespan(order=list(seq))
        if math.isfinite(v):
            seq_vals.append((seq, v))
    seq_vals.sort(key=lambda x: x[1])
    print(f"  告警次序枚举 {len(seq_vals)} 种：最好 {seq_vals[0][1]:.6f}（{seq_vals[0][0]}），"
          f"最差 {seq_vals[-1][1]:.6f}（{seq_vals[-1][0]}）")
    rows.append(("告警次序（6 种枚举）", seq_vals[0][1] - base, seq_vals[-1][1] - base))

    out = dict(base=base, rows=[dict(name=n, lo=lo, hi=hi) for n, lo, hi in rows])
    (WORK / "sensitivity_true.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已保存 sensitivity_true.json")
    for n, lo, hi in rows:
        print(f"  {n:<22} {lo:+.4f} / {hi:+.4f}")


if __name__ == "__main__":
    main()
