# AI assistance disclosure (2026 ShuWei Cup AI rules, item 7)
# Tool: OpenAI Codex | Model: GPT-6.2 Sol | Developer: OpenAI
# Model release date: 2026-11-17 (OpenAI public announcement).
# Recorded usage dates for this manuscript: November 20–21 and 24, 2026.
# Assistance scope: implementing random sampling, confidence intervals, and the sign test in Section 25.
# Source: manuscript reference [2] and Appendix A (AI Tool Usage Record).

"""第四问创新点 A：随机场景采样 + 胜率置信区间 + 配对显著性检验。

原做法是 62 个人工挑选的场景，报"49 胜 11 负 2 平"这样的点估计。
本脚本改为在扰动参数空间上做分层随机抽样，给出胜率及其不确定性。

参数空间（题面给定）：
  θ  ∈ [0°, 360°)
  R  ∈ [30, 50] m
  H   = 50 m（题面固定）
  t_rec ∈ (5, 30]
  失效车 ∈ {V1..V5}，或 不失效
  是否新增告警

为保证可复现，使用固定随机种子。
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np


import problem4 as q4  # noqa: E402

OUT = (Path(__file__).resolve().parent / "reproduced")


def wilson_ci(k, n, z=1.959963984540054):
    """胜率的 Wilson 置信区间（比正态近似更稳，适合小 n 或接近 0/1）。"""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def sign_test_p(wins, losses):
    """配对符号检验的双侧 p 值（精确二项）。"""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    # P(X <= k) * 2，X ~ Bin(n, 0.5)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def sample_scenarios(n, seed):
    """分层随机抽样：每个场景随机决定扰动组合与参数。"""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        has_new = rng.random() < 0.6
        theta = rng.uniform(0.0, 360.0)
        radius = rng.uniform(30.0, 50.0)
        fail = rng.choice([None] + list(q4.VEH_NAMES))
        t_rec = rng.uniform(6.0, 30.0)      # (5,30]，避开端点退化
        out.append(dict(idx=i, theta=theta, radius=radius, fail=fail, t_rec=t_rec,
                        has_new=has_new))
    return out


def make_scenario(s):
    th = s["theta"] if s["has_new"] else None
    rd = s["radius"] if s["has_new"] else None
    return q4.Scenario(
        sid=f"R{s['idx']:04d}",
        theta=th, radius=rd, fail_vehicle=s["fail"], t_rec=s["t_rec"],
        desc="random sample", search_seed=1000 + s["idx"])


def verdict(a, b):
    """a 相对 b 的胜负：先比 k，再比 t_last。"""
    if a["k"] != b["k"]:
        return 1 if a["k"] > b["k"] else -1
    gap = b["t_last"] - a["t_last"]
    if abs(gap) <= 1e-9:
        return 0
    return 1 if gap > 0 else -1


def main():
    OUT.mkdir(exist_ok=True)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261124
    print(f"随机场景数 {n}，随机种子 {seed}")

    samples = sample_scenarios(n, seed)
    cache, station_cache = {}, {}
    rows = []
    for i, s in enumerate(samples):
        sc = make_scenario(s)
        try:
            row = q4.simulate_scenario(sc, cache, 400, (0,))
        except Exception as exc:
            print(f"  [{i}] 跳过：{type(exc).__name__}: {exc}")
            continue
        # 增强保留
        try:
            from q4_enhanced_retention import evaluate_alternative
            enh, _ = evaluate_alternative(row, sc, station_cache)
            row["enhanced"] = enh
        except Exception as exc:
            print(f"  [{i}] enhanced 失败：{exc}")
            continue
        rows.append(dict(sample=s, res=row))
        if (i + 1) % 10 == 0:
            print(f"  已完成 {i+1}/{n}", flush=True)

    print(f"\n有效场景 {len(rows)} 个")
    if not rows:
        return 1

    vs_keep = [verdict(r["res"]["reschedule"], r["res"]["keep"]) for r in rows]
    vs_enh = [verdict(r["res"]["reschedule"], r["res"]["enhanced"]) for r in rows]

    def summarise(name, v):
        from collections import Counter
        c = Counter(v)
        w, l, t = c[1], c[-1], c[0]
        n2 = len(v)
        lo, hi = wilson_ci(w, n2)
        p = sign_test_p(w, l)
        print(f"\n{name}（n={n2}）")
        print(f"  胜 / 负 / 平 = {w} / {l} / {t}")
        print(f"  胜率 = {w/n2:.4f}，Wilson 95% CI = [{lo:.4f}, {hi:.4f}]")
        print(f"  配对符号检验双侧 p = {p:.3e}")
        return dict(n=n2, wins=w, losses=l, ties=t, rate=w / n2,
                    ci=(lo, hi), p_value=p)

    s_keep = summarise("重调度 vs 原保留", vs_keep)
    s_enh = summarise("重调度 vs 增强保留", vs_enh)

    # 按是否新增告警分层
    strata = {}
    for key in (True, False):
        sub = [r for r in rows if r["sample"]["has_new"] == key]
        if not sub:
            continue
        v = [verdict(r["res"]["reschedule"], r["res"]["enhanced"]) for r in sub]
        from collections import Counter
        c = Counter(v)
        w = c[1]
        lo, hi = wilson_ci(w, len(v))
        strata["new" if key else "no_new"] = dict(
            n=len(v), wins=w, losses=c[-1], ties=c[0], rate=w / len(v), ci=(lo, hi))
        print(f"\n分层（{'含新告警' if key else '不含新告警'}）n={len(v)}，"
              f"胜率 {w/len(v):.3f}，CI [{lo:.3f}, {hi:.3f}]")

    # 按恢复时刻分层
    bins = [(6, 12), (12, 20), (20, 31)]
    recovery_bins = []
    for lo_t, hi_t in bins:
        sub = [r for r in rows if lo_t <= r["sample"]["t_rec"] < hi_t]
        if not sub:
            continue
        v = [verdict(r["res"]["reschedule"], r["res"]["enhanced"]) for r in sub]
        from collections import Counter
        c = Counter(v)
        w = c[1]
        recovery_bins.append(dict(interval=[lo_t, hi_t], n=len(v), wins=w,
                                  losses=c[-1], ties=c[0], rate=w/len(v)))
        print(f"  恢复时刻 [{lo_t},{hi_t})：n={len(sub)}，"
              f"胜率 {w/len(sub):.3f}")

    out = dict(n_requested=n, n_valid=len(rows), seed=seed,
               vs_keep=s_keep, vs_enhanced=s_enh, strata=strata, recovery_bins=recovery_bins)
    filename = "q4_random_sampling.json" if (n, seed) == (120, 20261124) else f"q4_random_{n}_{seed}.json"
    (OUT / filename).write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已保存 {filename}")
    return 0 if len(rows) == n else 1


if __name__ == "__main__":
    raise SystemExit(main())


