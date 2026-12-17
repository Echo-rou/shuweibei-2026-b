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
"""T1 连续最优站及坐标精度校验。"""
from pathlib import Path
import itertools
import json
import math

import numpy as np

import model_common as mc

T1 = mc.target_xyz(*mc.ALERTS["T1"])
DECIMALS = 6


def distance_to_building(point, building):
    x, y = point
    _, x1, x2, y1, y2, _ = building
    return math.hypot(max(x1 - x, x - x2, 0), max(y1 - y, y - y2, 0))


def disk_feasible(point):
    return mc.in_field(point) and all(
        distance_to_building(point, b) >= mc.R_VEH - 1e-12 for b in mc.BUILDINGS
    )


def observable_t1(point):
    return (disk_feasible(point)
            and mc.ELEV_MIN <= mc.elevation_deg(point, T1) <= mc.ELEV_MAX
            and not mc.line_of_sight_blocked(point, T1))


def circle_intersections(center, radius, corner, offset):
    delta = corner - center
    distance = np.linalg.norm(delta)
    if distance == 0 or not abs(radius - offset) <= distance <= radius + offset:
        return []
    along = (radius**2 - offset**2 + distance**2) / (2 * distance)
    height = math.sqrt(max(0, radius**2 - along**2))
    unit = delta / distance
    normal = np.array([-unit[1], unit[0]])
    return [center + along * unit + sign * height * normal for sign in (-1, 1)]


def optimal_station():
    """在仰角上限圆上求离调度中心最近的可观测站。"""
    center = T1[:2]
    radius = (T1[2] - mc.H_CAM) / math.tan(math.radians(mc.ELEV_MAX))
    toward_dispatch = mc.O - center
    candidates = [center + radius * toward_dispatch / np.linalg.norm(toward_dispatch)]
    xmin, xmax, ymin, ymax = mc.FIELD
    margin = mc.R_VEH
    edges = [{xmin + margin, xmax - margin}, {ymin + margin, ymax - margin}]
    for _, x1, x2, y1, y2, _ in mc.BUILDINGS:
        edges[0].update((x1 - margin, x2 + margin))
        edges[1].update((y1 - margin, y2 + margin))
        for x, y in itertools.product((x1, x2), (y1, y2)):
            candidates.extend(circle_intersections(center, radius, np.array([x, y]), margin))
    # 最近几何可行点是圆在朝向调度中心方向的极值，或圆与几何边界的交点。
    for axis, values in enumerate(edges):
        for value in values:
            delta_sq = radius**2 - (value - center[axis])**2
            if delta_sq >= 0:
                for sign in (-1, 1):
                    p = center.copy()
                    p[axis] = value
                    p[1 - axis] += sign * math.sqrt(delta_sq)
                    candidates.append(p)
    exact = min((p for p in candidates if disk_feasible(p)),
                key=lambda p: (math.dist(p, mc.O), *p))
    if mc.line_of_sight_blocked(exact, T1):
        raise ValueError("T1 几何最优站的视线被遮挡，需重新求解站位。")

    scale = 10**DECIMALS
    neighbors = [(math.floor(x * scale) / scale, math.ceil(x * scale) / scale) for x in exact]
    return min((p for p in itertools.product(*neighbors) if observable_t1(p)),
               key=lambda p: (math.dist(p, exact), math.dist(p, mc.O), *p))


def write_result(station):
    distance = math.dist(station, T1[:2])
    result = dict(vehicle_geometry="disk_to_original_rectangle", target_xy=T1[:2].tolist(), station_xy=list(station),
                  horizontal_distance_m=round(distance, 9),
                  elevation_deg=round(mc.elevation_deg(station, T1), 9),
                  quality_Q_per_m=round(1 / distance, 9),
                  tie_break="Minimum distance to the dispatch center on the feasible elevation-limit arc.")
    with open(Path(__file__).resolve().with_name("problem1_results.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


def main():
    print(json.dumps(write_result(optimal_station()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

