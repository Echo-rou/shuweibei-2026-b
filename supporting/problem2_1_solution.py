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
"""Problem 2(1)：T2 双站交会定位精度模型 + 最优站对。

两种口径分开讨论：
  A 允许贴近目标：站址仅受题目给定可观测约束，最近距离由仰角上限 80° 自然给出；
  B 不允许贴近目标：附加工程安全距 R_SAFE（默认 10 m）。

精度指标取方位交会误差椭圆长半轴 sigma_max（Fisher 信息矩阵法）。
"""
from __future__ import annotations
from pathlib import Path
import math, json
import model_common as mc
import numpy as np

from model_common import (
    VEHICLES, ALERTS, target_xyz, observable, elevation_deg,
    euclid_path_time, path_free, bearing_deg, R_VEH,
    INTERSECTION_MIN_DEG, INTERSECTION_MAX_DEG,
)

SIGMA_AZ_DEG = 1.0          # 方位测量标准差
TRAVEL_LIMIT = 30.0         # 行驶时间上限
T2 = target_xyz(*ALERTS["T2"])
DH = T2[2] - 2.0            # 目标与相机高差
R_ELEV_MIN = DH / math.tan(math.radians(80.0))   # 仰角<=80° 强制的最小水平距离
R_SAFE = 10.0               # 情形B 附加安全距


def sigma_major(p1, p2, target=T2):
    """交会定位误差椭圆长半轴（deg 方位误差 -> m 位置误差）。"""
    r1 = float(np.linalg.norm(target[:2] - p1))
    r2 = float(np.linalg.norm(target[:2] - p2))
    a1, a2 = 1.0 / r1, 1.0 / r2
    gamma = abs(bearing_deg(p1, target) - bearing_deg(p2, target))
    gamma = min(gamma, 360 - gamma)
    sg = math.sin(math.radians(gamma))
    trace = a1 * a1 + a2 * a2
    disc = max(0.0, trace * trace - 4 * a1 * a1 * a2 * a2 * sg * sg)
    lam_min = 0.5 * (trace - math.sqrt(disc))
    s = math.degrees(SIGMA_AZ_DEG * math.pi / 180.0)  # 1° in rad, convert back
    # 用弧度计算再转米
    s_az_rad = math.radians(SIGMA_AZ_DEG)
    sigma = s_az_rad / math.sqrt(lam_min) if lam_min > 0 else float("inf")
    return dict(sigma_m=sigma, r1=r1, r2=r2, gamma=gamma,
                B=float(np.linalg.norm(p2 - p1)))


def collect_candidates(veh, r_min, step_phi=0.5, step_r=0.3, r_max=90.0, keep=4):
    """按观测方位角 phi 分组，保留每组最近的可观测/可达站点。"""
    p0 = VEHICLES[veh]
    by_phi = []
    for phi in np.arange(0.0, 360.0, step_phi):
        u = np.array([math.cos(math.radians(phi)), math.sin(math.radians(phi))])
        group = []
        r = r_min
        while r <= r_max:
            p = T2[:2] + r * u
            if observable(p, T2)[0] and euclid_path_time(p0, p) <= TRAVEL_LIMIT:
                group.append((r, p))
                if len(group) >= keep:
                    break
            r += step_r
        for rr, pp in group:
            if path_free(p0, pp):
                by_phi.append((phi, rr, pp, euclid_path_time(p0, pp)))
    return by_phi


def solve(r_min, r_label):
    reach = {v: collect_candidates(v, r_min) for v in VEHICLES}
    best = None
    names = list(VEHICLES)
    sigma_rad = math.radians(SIGMA_AZ_DEG)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            v1, v2 = names[i], names[j]
            for phi1, r1, p1, t1 in reach[v1]:
                for phi2, r2, p2, t2 in reach[v2]:
                    # 信息矩阵的最小特征值不超过任一单站权重。
                    if best is not None and sigma_rad * max(r1, r2) > best[0]["sigma_m"] + 1e-12:
                        continue
                    if np.linalg.norm(p1 - p2) < 2 * R_VEH + 1e-6:
                        continue
                    m = sigma_major(p1, p2)
                    if not (INTERSECTION_MIN_DEG <= m["gamma"] <= INTERSECTION_MAX_DEG):
                        continue
                    if best is None or m["sigma_m"] < best[0]["sigma_m"]:
                        best = (m, v1, p1, t1, phi1, v2, p2, t2, phi2)
    m, v1, p1, t1, phi1, v2, p2, t2, phi2 = best
    return dict(
        criterion="min sigma_major of bearing-intersection error ellipse",
        distance_regime=r_label,
        r_min_m=r_min,
        elevation_limit_min_r_m=R_ELEV_MIN,
        target_xy=T2[:2].tolist(),
        station1=dict(vehicle=v1, xy=[round(float(x), 3) for x in p1],
                      travel_s=round(t1, 3), elevation_deg=round(elevation_deg(p1, T2), 3),
                      phi_deg=round(phi1, 2), r_m=round(float(np.linalg.norm(T2[:2]-p1)), 3)),
        station2=dict(vehicle=v2, xy=[round(float(x), 3) for x in p2],
                      travel_s=round(t2, 3), elevation_deg=round(elevation_deg(p2, T2), 3),
                      phi_deg=round(phi2, 2), r_m=round(float(np.linalg.norm(T2[:2]-p2)), 3)),
        baseline_m=round(m["B"], 3),
        intersection_angle_deg=round(m["gamma"], 3),
        sigma_major_m=round(m["sigma_m"], 6),
    )


def clear_straight_route(start, end):
    if not all(mc.in_field(p) for p in (start, end)):
        return False
    return not any(mc.segment_intersects_rect_2d(
        start, end, (name, x0-R_VEH, x1+R_VEH, y0-R_VEH, y1+R_VEH, height))
        for name, x0, x1, y0, y1, height in mc.BUILDINGS)


def boundary_station(phi, radius):
    theta = math.radians(phi)
    return T2[:2] + radius * np.array([math.cos(theta), math.sin(theta)])


def solve_at_lower_bound(radius, label):
    """搜索达到理论下界的可行见证。每对站均位于连续最小距离圆上。"""
    best = None
    for phi in range(360):
        angles = (phi, (phi + 90) % 360)
        points = [boundary_station(angle, radius) for angle in angles]
        if any(not mc.feasible_vehicle_point(p) or mc.line_of_sight_blocked(p, T2)
               or not mc.ELEV_MIN <= elevation_deg(p, T2) <= mc.ELEV_MAX + 1e-12
               for p in points):
            continue
        if math.dist(*points) < 2 * R_VEH:
            continue
        options = []
        for p in points:
            options.append([(v, euclid_path_time(start, p)) for v, start in VEHICLES.items()
                            if euclid_path_time(start, p) <= TRAVEL_LIMIT
                            and clear_straight_route(start, p)])
        for v1, t1 in options[0]:
            for v2, t2 in options[1]:
                if v1 == v2:
                    continue
                key = (max(t1, t2), phi, v1, v2)
                if best is None or key < best[0]:
                    best = (key, angles, points, (v1, v2), (t1, t2))
    if best is None:
        raise ValueError(f"No feasible lower-bound witness for {label}")
    _, angles, points, names, times = best
    sigma_rad = math.radians(SIGMA_AZ_DEG)
    lower = sigma_rad * radius
    offsets = T2[:2] - np.array(points)
    jacobian = offsets[:, ::-1] * np.array([-1, 1]) / np.sum(offsets**2, axis=1)[:, None]
    sigma = sigma_rad / math.sqrt(float(np.linalg.eigvalsh(jacobian.T @ jacobian)[0]))
    if not math.isclose(sigma, lower, abs_tol=1e-12, rel_tol=0):
        raise ValueError(f"Witness for {label} does not attain the analytical bound")
    result = dict(criterion="continuous global optimum certified by attaining the analytical lower bound",
                  distance_regime=label, r_min_m=radius, elevation_limit_min_r_m=R_ELEV_MIN,
                  target_xy=T2[:2].tolist(), theoretical_lower_bound_m=lower,
                  sigma_major_m=sigma, intersection_angle_deg=mc.angle_diff(
                      bearing_deg(points[0], T2), bearing_deg(points[1], T2)),
                  baseline_m=math.dist(*points))
    for idx, (p, v, t, phi) in enumerate(zip(points, names, times, angles), 1):
        result[f"station{idx}"] = dict(vehicle=v, xy=p.tolist(), travel_s=t,
                                       elevation_deg=min(mc.ELEV_MAX, elevation_deg(p, T2)),
                                       phi_deg=phi, r_m=radius)
    return result


def main():
    print("R_ELEV_MIN =", R_ELEV_MIN)
    res_a = solve_at_lower_bound(R_ELEV_MIN, "A_allow_near_target")
    res_b = solve_at_lower_bound(R_SAFE, "B_no_near_target")
    grid_a = solve(max(R_ELEV_MIN + 0.05, 5.9), "A_allow_near_target")
    grid_b = solve(R_SAFE, "B_no_near_target")
    out = dict(problem="2(1)", case_A=res_a, case_B=res_b,
               grid_reference=dict(case_A=grid_a, case_B=grid_b))
    with open(Path(__file__).resolve().with_name("problem2_1_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
