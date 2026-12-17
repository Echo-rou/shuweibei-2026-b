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
"""Problem 1：T1 可观测区域、最优观测站与作图。"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

from model_common import (
    BUILDINGS, VEHICLES, O, R_VEH, elevation_deg,
)

from problem1_refine import T1, observable_t1, optimal_station, write_result


def grid_observability(step=0.35, is_observable=observable_t1):
    xs = np.arange(1.5, 100, step)
    ys = np.arange(1.5, 100, step)
    X, Y = np.meshgrid(xs, ys)
    mask = np.zeros_like(X, dtype=bool)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            mask[i, j] = is_observable((X[i, j], Y[i, j]))
    return X, Y, mask


def main():
    # 网格搜索 + 解析校验
    X, Y, mask = grid_observability(0.25)
    D = np.hypot(X - T1[0], Y - T1[1])
    Dm = np.where(mask, D, np.inf)
    idx = np.unravel_index(np.argmin(Dm), Dm.shape)
    gp = np.array([X[idx], Y[idx]])
    gr = D[idx]
    print("T1 horizontal position:", T1[:2], "height:", T1[2])
    print("grid best point:", gp, "r=", gr, "elev=", elevation_deg(gp, T1), "Q=", 1/gr)
    station = optimal_station()
    print("continuous optimum at report precision:", write_result(station))

    # 绘图
    fig, ax = plt.subplots(figsize=(8.2, 8))
    ax.pcolormesh(X, Y, mask, shading="auto", cmap="Greens", vmin=0, vmax=1)
    for name, x1, x2, y1, y2, h in BUILDINGS:
        ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, color="#777777", alpha=0.9))
        ax.text((x1+x2)/2, (y1+y2)/2, f"{name}\nh={h}m", ha="center", va="center", fontsize=8, color="white")
    for name, p in VEHICLES.items():
        ax.add_patch(Circle(p, R_VEH, fill=False, edgecolor="#1f77b4"))
        ax.plot(*p, "s", color="#1f77b4")
        ax.text(p[0]+1.8, p[1]+1.8, name, color="#1f77b4", fontsize=9)
    ax.plot(O[0], O[1], "ko", ms=5)
    ax.text(O[0]+1, O[1]-2.5, "O", fontsize=9)
    ax.plot(T1[0], T1[1], marker="^", color="red", ms=11)
    ax.text(T1[0]+1.5, T1[1]+1.5, "T1", color="red", fontsize=10)
    ax.plot(*station, marker="*", color="#d62728", ms=16)
    ax.annotate(f"S* ({station[0]:.6f}, {station[1]:.6f})", station,
                xytext=(-14, -35), textcoords="offset points", ha="right", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=3),
                arrowprops=dict(arrowstyle="-", color="#d62728"))
    ax.plot([O[0], T1[0]], [O[1], T1[1]], "r--", lw=1)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("x / m (east)"); ax.set_ylabel("y / m (north)")
    ax.set_title("Problem 1: T1 observable region (green), circular vehicle footprint")
    ax.set_aspect("equal")
    fig.savefig(Path(__file__).resolve().with_name("p1_observable_T1.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
