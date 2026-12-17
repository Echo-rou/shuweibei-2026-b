# AI assistance disclosure (2026 ShuWei Cup AI rules, item 7)
# Tool: OpenAI Codex | Model: GPT-6.2 Sol | Developer: OpenAI
# Model release date: 2026-11-17 (OpenAI public announcement).
# Recorded rerun and packaging date: 2026-11-24.
# Scope: rerunning the supplied independent Q1 geometry verifier and packaging it.

"""第一问独立复算：0.25 m 网格、圆盘净空、三维视线、80° 下界与并列取舍。
不导入附件包的求解脚本，仅使用题目数据，独立实现几何与判据。
"""
import json
import math

import numpy as np

# 题目数据（与 data/parameters.csv、base_alerts.csv 一致）
FIELD = (0.0, 100.0, 0.0, 100.0)
R_VEH, H_CAM, ELEV_MIN, ELEV_MAX = 1.5, 2.0, -10.0, 80.0
O = np.array([50.0, 50.0])
BUILDINGS = [("B1", 22.0, 34.0, 16.0, 26.0, 20.0),
             ("B2", 63.0, 79.0, 59.0, 71.0, 28.0),
             ("B3", 10.0, 24.0, 65.0, 76.0, 12.0),
             ("B4", 72.0, 86.0, 22.0, 34.0, 24.0),
             ("B5", 41.0, 51.0, 38.0, 46.0, 32.0)]
T1 = (30.0, 40.0, 45.0)

tx = O[0] + T1[1] * math.cos(math.radians(T1[0]))
ty = O[1] + T1[1] * math.sin(math.radians(T1[0]))
TGT = np.array([tx, ty, T1[2]])
STEP = 0.25


def grid_points(step=STEP):
    xs = np.arange(R_VEH, FIELD[1], step)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    return X.ravel(), Y.ravel()


def clearance(x, y):
    """点到最近原始矩形的水平距离（圆盘净空），逐建筑取最小值。"""
    d = np.full_like(x, np.inf)
    for _, x1, x2, y1, y2, _ in BUILDINGS:
        dx = np.maximum(np.maximum(x1 - x, 0.0), x - x2)
        dy = np.maximum(np.maximum(y1 - y, 0.0), y - y2)
        d = np.minimum(d, np.hypot(dx, dy))
    return d


def square_blocked(x, y):
    """外扩矩形（保守方角）判据：严格内点视为不可行。"""
    bad = np.zeros(x.shape, dtype=bool)
    for _, x1, x2, y1, y2, _ in BUILDINGS:
        bad |= (x1 - R_VEH < x) & (x < x2 + R_VEH) & (y1 - R_VEH < y) & (y < y2 + R_VEH)
    return bad


def elevation(x, y):
    return np.degrees(np.arctan2(TGT[2] - H_CAM, np.hypot(TGT[0] - x, TGT[1] - y)))


def los_blocked(x, y):
    """三维闭线段与轴对齐长方体的 slab 判据（相切算遮挡）。"""
    blocked = np.zeros(x.shape, dtype=bool)
    origin = (x, y, np.full_like(x, H_CAM))
    delta = (TGT[0] - x, TGT[1] - y, TGT[2] - np.full_like(x, H_CAM))
    for _, x1, x2, y1, y2, hz in BUILDINGS:
        lo = (x1, y1, 0.0)
        hi = (x2, y2, hz)
        t0 = np.zeros_like(x)
        t1 = np.ones_like(x)
        alive = np.ones_like(x, dtype=bool)
        for k in range(3):
            dk = delta[k]
            a = origin[k]
            flat = np.abs(dk) <= 1e-12
            safe = np.where(flat, 1.0, dk)
            ta = (lo[k] - a) / safe
            tb = (hi[k] - a) / safe
            tmin = np.where(flat, -np.inf, np.minimum(ta, tb))
            tmax = np.where(flat, np.inf, np.maximum(ta, tb))
            outside = flat & ((a < lo[k] - 1e-12) | (a > hi[k] + 1e-12))
            alive &= ~outside
            t0 = np.maximum(t0, tmin)
            t1 = np.minimum(t1, tmax)
        blocked |= alive & (t0 <= t1 + 1e-12)
    return blocked


def region_counts():
    X, Y = grid_points()
    in_field = (X >= FIELD[0] + R_VEH) & (X <= FIELD[1] - R_VEH) & (Y >= FIELD[2] + R_VEH) & (Y <= FIELD[3] - R_VEH)
    clr_ok = clearance(X, Y) >= R_VEH - 1e-12
    ang_ok = (elevation(X, Y) >= ELEV_MIN) & (elevation(X, Y) <= ELEV_MAX)
    seen = ~los_blocked(X, Y)
    square = in_field & ~square_blocked(X, Y) & ang_ok & seen
    disk = in_field & clr_ok & ang_ok & seen
    extra = disk & ~square
    return dict(grid=len(X), square=int(square.sum()), disk=int(disk.sum()), extra=int(extra.sum()),
                extra_pts=sorted(zip(X[extra].round(4).tolist(), Y[extra].round(4).tolist())),
                square_pts=(X[square], Y[square]))


def analytic_bound():
    return (T1[2] - H_CAM) / math.tan(math.radians(ELEV_MAX))


def station_check(p):
    x, y = p
    dx = np.maximum(np.maximum(22.0 - x, 0.0), x - 79.0)
    d = []
    for _, x1, x2, y1, y2, _ in BUILDINGS:
        ddx = max(x1 - x, 0.0, x - x2)
        ddy = max(y1 - y, 0.0, y - y2)
        d.append(math.hypot(ddx, ddy))
    clr = min(d)
    r = math.hypot(TGT[0] - x, TGT[1] - y)
    el = math.degrees(math.atan2(TGT[2] - H_CAM, r))
    blk = bool(los_blocked(np.array([x]), np.array([y]))[0])
    return dict(clearance=clr, clearance_ok=clr >= R_VEH - 1e-12, r=r, elevation=el,
                elevation_ok=ELEV_MIN <= el <= ELEV_MAX, los_blocked=blk)


def circle_candidates(center, radius, margin=R_VEH):
    """仰角下限圆与可行域边界的解析交点集合。"""
    cands = []
    direction = O - np.array(center)
    cands.append(np.array(center) + radius * direction / np.linalg.norm(direction))
    xs = {FIELD[0] + margin, FIELD[1] - margin}
    ys = {FIELD[2] + margin, FIELD[3] - margin}
    corners = []
    for _, x1, x2, y1, y2, _ in BUILDINGS:
        xs.update((x1 - margin, x2 + margin))
        ys.update((y1 - margin, y2 + margin))
        corners += [(x1, y1), (x1, y2), (x2, y1), (x2, y2)]
    for cx, cy in corners:
        delta = np.array([cx, cy]) - np.array(center)
        dist = np.linalg.norm(delta)
        if dist == 0 or not abs(radius - margin) <= dist <= radius + margin:
            continue
        along = (radius ** 2 - margin ** 2 + dist ** 2) / (2 * dist)
        height = math.sqrt(max(0.0, radius ** 2 - along ** 2))
        unit = delta / dist
        normal = np.array([-unit[1], unit[0]])
        for sign in (-1, 1):
            cands.append(np.array(center) + along * unit + sign * height * normal)
    for axis, values in ((0, xs), (1, ys)):
        for value in values:
            rest = radius ** 2 - (value - center[axis]) ** 2
            if rest >= 0:
                for sign in (-1, 1):
                    p = np.array(center, dtype=float)
                    p[axis] = value
                    p[1 - axis] += sign * math.sqrt(rest)
                    cands.append(p)
    return cands


def sweep(n=360001):
    center = np.array([TGT[0], TGT[1]])
    radius = analytic_bound()
    th = np.linspace(0.0, 2 * math.pi, n)
    X = center[0] + radius * np.cos(th)
    Y = center[1] + radius * np.sin(th)
    ok = (X >= FIELD[0] + R_VEH) & (X <= FIELD[1] - R_VEH) & (Y >= FIELD[2] + R_VEH) & (Y <= FIELD[3] - R_VEH)
    ok &= clearance(X, Y) >= R_VEH - 1e-12
    ok &= ~los_blocked(X, Y)
    dO = np.hypot(X - O[0], Y - O[1])
    dO = np.where(ok, dO, np.inf)
    idx = int(np.argmin(dO))
    return dict(n=int(ok.sum()), best=(float(X[idx]), float(Y[idx])), dist_to_O=float(dO[idx]))


def main():
    print("=== 第一问 独立复算 ===")
    rb = analytic_bound()
    print(f"解析仰角下界 r >= (45-2)/tan80 = {rb:.9f} m")
    rc = region_counts()
    print(f"网格点数 {rc['grid']}；方角外扩可观测 {rc['square']}；圆盘净空可观测 {rc['disk']}；差值 {rc['extra']}")
    assert (rc["square"], rc["disk"]) == (90412, 90437), "网格计数与论文表 4 不符"
    near = {}
    for x, y in rc["extra_pts"]:
        best = min(BUILDINGS, key=lambda b: math.hypot(max(b[1] - x, 0, x - b[2]), max(b[3] - y, 0, y - b[4])))
        near[best[0]] = near.get(best[0], 0) + 1
    print("新增 25 点按最近建筑分布:", near)

    stat = (80.5, 63.648651)
    sc = station_check(stat)
    print(f"发布站点 {stat}: 净空 {sc['clearance']:.6f} (>=1.5 {sc['clearance_ok']})，"
          f"r={sc['r']:.9f}，仰角 {sc['elevation']:.9f}°，视线遮挡 {sc['los_blocked']}")
    print(f"质量 Q = 1/r = {1/sc['r']:.9f} 1/m")
    assert sc["clearance_ok"] and not sc["los_blocked"] and 79.0 < sc["elevation"] <= 80.0

    ex = station_check((20.9, 14.9))
    print(f"对照点 (20.9,14.9): 净空 {ex['clearance']:.6f}，仰角 {ex['elevation']:.6f}°，"
          f"视线遮挡 {ex['los_blocked']} → 仍在可观测域外")

    cands = circle_candidates((TGT[0], TGT[1]), rb)
    feas = []
    for p in cands:
        ok = (FIELD[0] + R_VEH <= p[0] <= FIELD[1] - R_VEH) and (FIELD[2] + R_VEH <= p[1] <= FIELD[3] - R_VEH)
        if not ok:
            continue
        d = min(math.hypot(max(x1 - p[0], 0.0, p[0] - x2), max(y1 - p[1], 0.0, p[1] - y2))
                for _, x1, x2, y1, y2, _ in BUILDINGS)
        if d < R_VEH - 1e-12:
            continue
        if los_blocked(np.array([p[0]]), np.array([p[1]]))[0]:
            continue
        feas.append(p)
    best = min(feas, key=lambda p: (math.hypot(*(p - O)), p[0], p[1]))
    print(f"解析候选 {len(cands)} 个，可观测 {len(feas)} 个，最近调度中心者 "
          f"({best[0]:.9f}, {best[1]:.9f})，到 O {math.hypot(*(best - O)):.9f} m")
    print(f"该点位于 B2 东侧外扩边 x=80.5，y = {best[1]:.9f}（六位向下舍入到可行侧得到 63.648651）")
    print(f"圆半径闭合校验: |best-T1| = {math.hypot(best[0]-TGT[0], best[1]-TGT[1]):.12f} vs 下界 {rb:.12f}")

    sw = sweep()
    d = math.hypot(sw["best"][0] - 80.5, sw["best"][1] - 63.648651)
    print(f"360,001 方向等距扫描: 可观测 {sw['n']} 个；最优点 ({sw['best'][0]:.9f}, {sw['best'][1]:.9f})，"
          f"与连续站相距 {d*1000:.4f} mm")
    print(f"扫描最优到 O 距离 {sw['dist_to_O']:.9f} m vs 连续站 {math.hypot(stat[0]-50, stat[1]-50):.9f} m")
    assert d < 2e-4, "扫描采样偏离连续站过大"

    print("\n结论: 90,412 / 90,437 / 7.582060170 / 80.5,63.648651 / Q=0.131890261 全部独立复现。")
    json.dump(dict(analytic_bound=rb, square=rc["square"], disk=rc["disk"], extra=rc["extra"],
                   station=stat, r=sc["r"], elevation=sc["elevation"], Q=1 / sc["r"],
                   sweep_best=sw["best"], sweep_gap_mm=d * 1000, extra_by_building=near),
              open("q1_independent.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
