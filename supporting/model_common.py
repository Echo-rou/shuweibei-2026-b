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
"""B题公共数据、几何与观测模型。"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

import numpy as np

FIELD = (0.0, 100.0, 0.0, 100.0)
R_VEH = 1.5
H_CAM = 2.0
SPEED = 3.0
PAN_TILT_RATE = 30.0  # deg/s
ELEV_MIN, ELEV_MAX = -10.0, 80.0
INTERSECTION_MIN_DEG, INTERSECTION_MAX_DEG = 10.0, 170.0
OBS_DURATION = 5.0
O = np.array([50.0, 50.0])

BUILDINGS = [
    ("B1", 22.0, 34.0, 16.0, 26.0, 20.0),
    ("B2", 63.0, 79.0, 59.0, 71.0, 28.0),
    ("B3", 10.0, 24.0, 65.0, 76.0, 12.0),
    ("B4", 72.0, 86.0, 22.0, 34.0, 24.0),
    ("B5", 41.0, 51.0, 38.0, 46.0, 32.0),
]
VEHICLES = {
    "V1": np.array([15.0, 14.0]),
    "V2": np.array([88.0, 10.0]),
    "V3": np.array([14.0, 86.0]),
    "V4": np.array([88.0, 68.0]),
    "V5": np.array([50.0, 93.0]),
}
ALERTS = {
    "T1": (30.0, 40.0, 45.0),
    "T2": (150.0, 45.0, 35.0),
    "T3": (285.0, 38.0, 55.0),
}


def target_xy(theta_deg: float, radius: float) -> np.ndarray:
    th = math.radians(theta_deg)
    return O + radius * np.array([math.cos(th), math.sin(th)])


def target_xyz(theta_deg: float, radius: float, height: float) -> np.ndarray:
    return np.r_[target_xy(theta_deg, radius), height]


def point_in_inflated_building(p: Sequence[float], margin: float = R_VEH) -> bool:
    x, y = p
    for _, x1, x2, y1, y2, _ in BUILDINGS:
        if (x1 - margin) < x < (x2 + margin) and (y1 - margin) < y < (y2 + margin):
            return True
    return False


def in_field(p: Sequence[float], margin: float = R_VEH) -> bool:
    x, y = p
    return FIELD[0] + margin <= x <= FIELD[1] - margin and FIELD[2] + margin <= y <= FIELD[3] - margin


def feasible_vehicle_point(p: Sequence[float]) -> bool:
    return in_field(p) and not point_in_inflated_building(p)


def segment_intersects_box_3d(a: np.ndarray, b: np.ndarray, box: Sequence[float], eps: float = 1e-9) -> bool:
    """闭线段与轴对齐长方体是否相交（含边界/相切），slab 法。"""
    _, x1, x2, y1, y2, hz = box
    lo = np.array([x1, y1, 0.0])
    hi = np.array([x2, y2, hz])
    d = b - a
    t0, t1 = 0.0, 1.0
    for k in range(3):
        if abs(d[k]) <= eps:
            if a[k] < lo[k] - eps or a[k] > hi[k] + eps:
                return False
            continue
        ta = (lo[k] - a[k]) / d[k]
        tb = (hi[k] - a[k]) / d[k]
        if ta > tb:
            ta, tb = tb, ta
        t0 = max(t0, ta)
        t1 = min(t1, tb)
        if t0 > t1 + eps:
            return False
    return True


def segment_intersects_rect_2d(a: np.ndarray, b: np.ndarray, rect: Sequence[float]) -> bool:
    """兼容旧调用的二维闭矩形相交判据（固定 z=-1，不与任何建筑相交）。"""
    _, x1, x2, y1, y2, _ = rect
    aa = np.array([a[0], a[1], -1.0])
    bb = np.array([b[0], b[1], -1.0])
    return segment_intersects_box_3d(aa, bb, (_, x1, x2, y1, y2, 1.0))


def line_of_sight_blocked(p: Sequence[float], target: Sequence[float]) -> bool:
    """三维视线与任意长方体接触或穿越均视为遮挡。"""
    a = np.array([p[0], p[1], H_CAM], dtype=float)
    b = np.array([target[0], target[1], target[2]], dtype=float)
    for box in BUILDINGS:
        if segment_intersects_box_3d(a, b, box):
            return True
    return False


def elevation_deg(p: Sequence[float], target: Sequence[float]) -> float:
    d = np.hypot(target[0] - p[0], target[1] - p[1])
    return math.degrees(math.atan2(target[2] - H_CAM, d))


def observable(p: Sequence[float], target: Sequence[float]) -> Tuple[bool, str]:
    if not feasible_vehicle_point(p):
        return False, "vehicle_geometry"
    if not (ELEV_MIN <= elevation_deg(p, target) <= ELEV_MAX):
        return False, "elevation"
    if line_of_sight_blocked(p, target):
        return False, "occlusion"
    return True, "ok"


def bearing_deg(p: Sequence[float], target: Sequence[float]) -> float:
    return math.degrees(math.atan2(target[1] - p[1], target[0] - p[0]))


def angle_diff(a: float, b: float) -> float:
    """两方位角的最小夹角，[0,180]。"""
    return abs((a - b + 180) % 360 - 180)


def slew_time(from_az: float, from_el: float, to_az: float, to_el: float) -> float:
    return max(angle_diff(from_az, to_az), abs(to_el - from_el)) / PAN_TILT_RATE


def path_free(a: np.ndarray, b: np.ndarray, inflate: float = R_VEH) -> bool:
    """车辆圆盘中心路径是否全程满足几何约束。"""
    n = max(2, int(math.ceil(np.linalg.norm(b - a) / 0.25)) + 1)
    for p in np.linspace(a, b, n):
        if not feasible_vehicle_point(p):
            return False
    return True


def euclid_path_time(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(b - a) / SPEED)


def travel_time(a: np.ndarray, b: np.ndarray) -> float:
    """若直线可行取直线，否则做栅格 A*（0.5 m）。"""
    if path_free(a, b):
        return euclid_path_time(a, b)
    step = 0.5
    xmin, xmax, ymin, ymax = 1.5, 98.5, 1.5, 98.5
    nx, ny = int(round((xmax - xmin) / step)) + 1, int(round((ymax - ymin) / step)) + 1

    def idx(p):
        i = int(round((p[0] - xmin) / step))
        j = int(round((p[1] - ymin) / step))
        return j * nx + i

    def pt(k):
        j, i = divmod(k, nx)
        return np.array([xmin + i * step, ymin + j * step])

    start, goal = idx(a), idx(b)
    g = {start: 0.0}
    came = {}
    import heapq
    pq = [(0.0, start)]
    dirs = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]
    visited = set()
    while pq:
        f, cur = heapq.heappop(pq)
        if cur == goal:
            break
        if cur in visited:
            continue
        visited.add(cur)
        cp = pt(cur)
        for di, dj in dirs:
            i = cur % nx + di
            j = cur // nx + dj
            if not (0 <= i < nx and 0 <= j < ny):
                continue
            nb = j * nx + i
            if nb in visited:
                continue
            npnt = pt(nb)
            if not feasible_vehicle_point(npnt):
                continue
            w = np.linalg.norm(npnt - cp) / SPEED
            ng = g[cur] + w
            if ng + 1e-12 < g.get(nb, float("inf")):
                g[nb] = ng
                came[nb] = cur
                h = np.linalg.norm(npnt - pt(goal)) / SPEED
                heapq.heappush(pq, (ng + h, nb))
    if goal not in g:
        return float("inf")
    return g[goal]
