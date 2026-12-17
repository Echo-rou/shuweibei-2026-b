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
"""Problem 4：基于冻结 Problem 2(2) 基线的扰动重调度与方案比较。

运行:
  PYTHONPATH=<workspace>/.deps python problem4.py
输出:
  problem4_official.json, independent_acceptance.json

仿真口径：
- 基线直接读取 frozen_baseline.json；禁止用自建 Problem2 调度替代。
- 按冻结路径路径插值回放，精确复现 starts 与逐车事件。
- 在恢复前有效启动的警报冻结；恢复后只调度尚未启动的警报。
- 失效车在 t=5 退出，调度中心在 t_rec 收到通知。
- 通信中断期间继续执行原任务，命令只在 t_rec 后生效。
- 成功按观测开始事件统计（两车均到站且指向完成）；N 包含新增警报；未完成 t_last=60。
"""
from __future__ import annotations
from pathlib import Path

import copy
import itertools
import json
import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import model_common as mc
from paper_baseline import BASELINE_PATH, BaselineError, load_paper_baseline

EPS = 1e-9
INF = float("inf")
WINDOW = 60.0
DISTURB_T = 5.0
HOME_AZ, HOME_EL = 0.0, 0.0
VEH_NAMES = list(mc.VEHICLES.keys())
ALERT_NAMES = ["T1", "T2", "T3"]
TARGETS = {k: mc.target_xyz(*v) for k, v in mc.ALERTS.items()}
NEW_TARGET_H = 50.0
CAND_STEP = 2.0
try:
    FROZEN, FROZEN_SHA256 = load_paper_baseline()
except BaselineError as exc:
    if __name__ == "__main__":
        raise SystemExit(str(exc)) from None
    raise
FROZEN_STARTS = {k: float(v) for k, v in FROZEN["starts"].items()}
FROZEN_TIMELINES = FROZEN["timelines"]
FROZEN_SLOTS = {
    a: [(pair[i], np.array(pair[i + 1], float)) for i in (0, 2)]
    for a, pair in FROZEN["schedule"].items()
}


# ---------------------------------------------------------------- 几何 / 站点 / 路径

def observable_3d(p: np.ndarray, target: np.ndarray) -> bool:
    return _observable(tuple(p), tuple(target))


@lru_cache(maxsize=100_000)
def _observable(p: tuple, target: tuple) -> bool:
    return mc.observable(p, target)[0]


def valid_station_pair(slots: Sequence[Tuple[str, np.ndarray]], target: np.ndarray) -> bool:
    if len(slots) != 2:
        return False
    for _, _p in slots:
        if np.atleast_1d(np.asarray(_p, float)).shape != (2,):
            return False
    (v1, p1), (v2, p2) = slots
    if v1 == v2 or math.dist(p1, p2) < 2 * mc.R_VEH - EPS:
        return False
    if not (observable_3d(p1, target) and observable_3d(p2, target)):
        return False
    angle = mc.angle_diff(mc.bearing_deg(p1, target), mc.bearing_deg(p2, target))
    return mc.INTERSECTION_MIN_DEG - EPS <= angle <= mc.INTERSECTION_MAX_DEG + EPS


def new_target_xyz(theta: float, radius: float) -> np.ndarray:
    return mc.target_xyz(theta, radius, NEW_TARGET_H)


def make_candidates(target: np.ndarray, step: float = CAND_STEP) -> List[np.ndarray]:
    pts: List[np.ndarray] = []
    g = np.arange(mc.R_VEH, 100.0, step)
    for x in g:
        for y in g:
            p = np.array([x, y], float)
            if observable_3d(p, target):
                pts.append(p)
    pts.sort(key=lambda p: (round(float(np.linalg.norm(target[:2] - p)), 6), p[0], p[1]))
    return pts


BASE_CANDIDATES = {a: make_candidates(t) for a, t in TARGETS.items()}

_INFLATED = [(x1 - mc.R_VEH, x2 + mc.R_VEH, y1 - mc.R_VEH, y2 + mc.R_VEH)
             for _, x1, x2, y1, y2, _ in mc.BUILDINGS]
_CORNERS = [np.array([cx, cy], float)
            for x1, x2, y1, y2 in _INFLATED
            for cx in (x1, x2) for cy in (y1, y2)]
_TRAVEL_CACHE: Dict[Tuple[float, float, float, float], float] = {}
_EDGE_CACHE: Dict[Tuple[float, float, float, float], bool] = {}


def _seg_key(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float, float]:
    ka = (float(a[0]), float(a[1]))
    kb = (float(b[0]), float(b[1]))
    return (ka[0], ka[1], kb[0], kb[1]) if ka <= kb else (kb[0], kb[1], ka[0], ka[1])


def segment_feasible(a: np.ndarray, b: np.ndarray) -> bool:
    """允许接触膨胀矩形边界，用参数区间判定线段是否进入内部。"""
    key = _seg_key(a, b)
    if key in _EDGE_CACHE:
        return _EDGE_CACHE[key]
    for x1, x2, y1, y2 in _INFLATED:
        enter, leave = 0.0, 1.0
        for i, (lo, hi) in enumerate(((x1, x2), (y1, y2))):
            delta = b[i] - a[i]
            if delta == 0.0:
                if not lo < a[i] < hi:
                    break
                continue
            edge1, edge2 = (lo - a[i]) / delta, (hi - a[i]) / delta
            enter = max(enter, min(edge1, edge2))
            leave = min(leave, max(edge1, edge2))
            if leave - enter <= EPS:
                break
        else:
            _EDGE_CACHE[key] = False
            return False
    _EDGE_CACHE[key] = True
    return True


_CORNER_EDGES = {(i, j): segment_feasible(_CORNERS[i], _CORNERS[j])
                 for i in range(len(_CORNERS)) for j in range(i + 1, len(_CORNERS))}


def travel(a: np.ndarray, b: np.ndarray) -> float:
    """带缓存的可视性图最短路：直线可行取直线，否则绕膨胀建筑角点。"""
    key = _seg_key(a, b)
    if key in _TRAVEL_CACHE:
        return _TRAVEL_CACHE[key]
    if not mc.feasible_vehicle_point(a) or not mc.feasible_vehicle_point(b):
        _TRAVEL_CACHE[key] = INF
        return INF
    if segment_feasible(a, b):
        val = float(np.linalg.norm(b - a) / mc.SPEED)
        _TRAVEL_CACHE[key] = val
        return val
    nodes = [np.asarray(a, float), np.asarray(b, float)] + _CORNERS
    n = len(nodes)
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            ok = _CORNER_EDGES[(i - 2, j - 2)] if i >= 2 and j >= 2 else segment_feasible(nodes[i], nodes[j])
            if ok:
                w = float(np.linalg.norm(nodes[j] - nodes[i]) / mc.SPEED)
                adj[i].append((j, w))
                adj[j].append((i, w))
    dist = [INF] * n
    dist[0] = 0.0
    import heapq
    pq = [(0.0, 0)]
    seen = [False] * n
    while pq:
        d, u = heapq.heappop(pq)
        if seen[u]:
            continue
        seen[u] = True
        if u == 1:
            break
        for v, w in adj[u]:
            if d + w < dist[v]:
                dist[v] = d + w
                heapq.heappush(pq, (dist[v], v))
    val = dist[1]
    _TRAVEL_CACHE[key] = val
    return val


def terminal(p: np.ndarray, target: np.ndarray) -> Tuple[float, float]:
    return mc.bearing_deg(p, target), mc.elevation_deg(p, target)


# ---------------------------------------------------------------- 冻结基线回放

def point_on_path(path: Sequence[Sequence[float]], t: float, depart_t: float, arrive_t: float) -> np.ndarray:
    """按冻结 waypoints 的折线长度归一化，再映射到 [depart_t, arrive_t] 时间区间。"""
    pts = [np.array(q, float) for q in path]
    if not pts:
        return np.zeros(2)
    if t <= depart_t:
        return pts[0].copy()
    if t >= arrive_t:
        return pts[-1].copy()
    seg_lens = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]
    total = sum(seg_lens)
    if total <= EPS:
        return pts[-1].copy()
    s = (t - depart_t) / (arrive_t - depart_t) * total
    acc = 0.0
    for i, seg in enumerate(seg_lens):
        if seg <= EPS:
            continue
        if acc + seg >= s:
            return pts[i] + (pts[i + 1] - pts[i]) * ((s - acc) / seg)
        acc += seg
    return pts[-1].copy()


@dataclass
class Continuation:
    target: str
    station: np.ndarray
    ready_at: float
    events: List[Dict]


@dataclass
class ReplayState:
    time: float
    pos: np.ndarray
    az: float
    el: float
    phase: str
    remaining: Optional[float]
    target: Optional[str]
    available_at: float
    continuation: Optional[Continuation] = None
    committed_events: List[Dict] = field(default_factory=list)

    def record(self) -> Dict:
        return dict(time=self.time, pos=self.pos.tolist(), az_deg=self.az, el_deg=self.el,
                    phase=self.phase, remaining_s=self.remaining, target=self.target,
                    available_at=self.available_at)


def gimbal_at(az: float, el: float, to_az: float, to_el: float,
              elapsed: float) -> Tuple[float, float]:
    da = (to_az - az + 180) % 360 - 180
    de = to_el - el
    limit = elapsed * mc.PAN_TILT_RATE
    return az + math.copysign(min(abs(da), limit), da), el + math.copysign(min(abs(de), limit), de)


def baseline_state_at(veh: str, t: float, prefix: List[Dict],
                      viable_alerts: Sequence[str]) -> ReplayState:
    """从实际事件回放恢复时的位姿和当前阶段。"""
    if not prefix:
        return ReplayState(t, mc.VEHICLES[veh].copy(), HOME_AZ, HOME_EL, "idle", 0.0, None, t)

    last = prefix[-1]
    target = last["target"]
    leg = [e for e in FROZEN_TIMELINES[veh] if e["target"] == target]
    depart, arrive, pointed, start, end, reset = leg
    station = np.asarray(arrive["pos"], float).ravel()[:2]
    az, el = terminal(station, TARGETS[target])
    reset_done = reset["t"] + reset["duration_s"]
    if last["event"] == "depart":
        pos = point_on_path(depart["path"], t, depart["t"], arrive["t"])
        phase, remaining = "travel", max(0.0, arrive["t"] - t)
        az, el = HOME_AZ, HOME_EL
    elif last["event"] == "arrive":
        pos = station
        phase, remaining = "pointing", max(0.0, pointed["t"] - t)
        az, el = gimbal_at(HOME_AZ, HOME_EL, az, el, t - arrive["t"])
    elif last["event"] == "pointing_done":
        pos = station
        phase = "waiting"
        remaining = max(0.0, start["t"] - t) if target in viable_alerts else None
    elif last["event"] == "obs_start":
        return ReplayState(t, station, az, el, "observing", max(0.0, end["t"] - t),
                           target, max(t, reset_done), committed_events=[end, reset])
    elif t < reset_done:
        az, el = gimbal_at(az, el, HOME_AZ, HOME_EL, t - reset["t"])
        return ReplayState(t, station, az, el, "resetting", reset_done - t, target, reset_done)
    else:
        return ReplayState(t, station, HOME_AZ, HOME_EL, "idle", 0.0, None, t)

    continuation = Continuation(target, station, max(t, pointed["t"]),
                                [e for e in leg[:3] if e["t"] >= t])
    return ReplayState(t, pos, az, el, phase, remaining, target, t, continuation)


def replay_until(sc: Scenario) -> Tuple[Dict[str, List[Dict]], Dict[str, ReplayState]]:
    """双方共享的实际历史。失效会中止双站同步，并阻塞该车搭档的后续原任务。"""
    timelines: Dict[str, List[Dict]] = {v: [] for v in VEH_NAMES}
    blocked = set()
    viable = []
    for a in FROZEN["order"]:
        slots = FROZEN_SLOTS[a]
        start = FROZEN_STARTS[a]
        assigned = {v for v, _ in slots}
        viable_pair = (valid_station_pair(slots, TARGETS[a]) and not assigned & blocked
                       and not (sc.fail_vehicle in assigned and start >= DISTURB_T))
        if viable_pair:
            viable.append(a)
        for v, _ in slots:
            if v in blocked:
                continue
            cutoff = DISTURB_T if v == sc.fail_vehicle else sc.t_rec
            timelines[v].extend(e for e in FROZEN_TIMELINES[v]
                                if e["target"] == a and e["t"] < cutoff
                                and (viable_pair or e["event"] in ("depart", "arrive", "pointing_done")))
        if not viable_pair:
            blocked.update(assigned)
    recovery = {}
    for v in VEH_NAMES:
        cutoff = DISTURB_T if v == sc.fail_vehicle else sc.t_rec
        recovery[v] = baseline_state_at(v, cutoff, timelines[v], viable)
    return timelines, recovery


# ---------------------------------------------------------------- 扰动场景

@dataclass
class Scenario:
    sid: str
    theta: Optional[float]
    radius: Optional[float]
    fail_vehicle: Optional[str]
    t_rec: float
    desc: str
    search_seed: Optional[int]

    def input_record(self) -> Dict:
        return dict(
            id=self.sid,
            disturbance_time_s=DISTURB_T,
            new_alert=(None if self.theta is None else dict(theta_deg=self.theta, R_m=self.radius, H_m=NEW_TARGET_H)),
            failed_vehicle=self.fail_vehicle,
            failure_exit_s=DISTURB_T if self.fail_vehicle else None,
            failure_notification_s=self.t_rec if self.fail_vehicle else None,
            communication_outage=[DISTURB_T, self.t_rec],
            communication_policy="[5,t_rec) continue current tasks; new commands effective only at t_rec",
            failure_policy="withdraw at t=5; dispatch center notified at t_rec",
            description=self.desc,
        )


def build_scenarios() -> List[Scenario]:
    new_alerts = [("N1", 75.0, 35.0), ("N2", 195.0, 48.0), ("N3", 315.0, 40.0)]
    recs = [8.0, 20.0, 30.0]
    outage_seeds = {8.0: 156, 20.0: 163, 30.0: 163}
    new_alert_outage_seeds = {8.0: 135, 30.0: 142}
    sc: List[Scenario] = [
        Scenario("NO_DISTURBANCE", None, None, None, 5.0, "无扰动回放验证", None),
        Scenario("VERIFY_F_V1_ONLY", None, None, "V1", 20.0, "V1 失效验证", 212),
    ]
    for sid, th, r in new_alerts:
        sc.append(Scenario(sid + "_only", th, r, None, 5.0, "仅新警报", 149))
    for v in VEH_NAMES:
        sc.append(Scenario("F_" + v + "_only", None, None, v, 5.0, "仅车辆失效", 163))
    for tr in recs:
        outage = Scenario("C_%d_only" % tr, None, None, None, tr, "仅通信中断", outage_seeds[tr])
        sc.append(outage)
        if tr == 20.0:
            sc.append(replace(outage, sid="VERIFY_C_20_ONLY", desc="C_20_only 同配置重复回放"))
    for (sid, th, r), tr, v in itertools.product(new_alerts, recs, VEH_NAMES):
        sc.append(Scenario("%s_F%s_C%d" % (sid, v[1:], tr), th, r, v, tr, "新警报+失效+通信中断",
                           outage_seeds[tr]))
    for (sid, th, r), tr in itertools.product(new_alerts, [8.0, 30.0]):
        sc.append(Scenario("%s_C%d" % (sid, tr), th, r, None, tr, "新警报+通信中断",
                           new_alert_outage_seeds[tr]))
    return sc


# ---------------------------------------------------------------- 方案仿真

@dataclass
class Plan:
    routes: Dict[str, List[Tuple[str, np.ndarray]]]
    recovery: Dict[str, ReplayState]
    prefix: Dict[str, List[Dict]]
    release: Dict[str, float]


def initial_vehicle_states(recovery: Dict[str, ReplayState]) -> Dict:
    states = {}
    for v, r in recovery.items():
        committed = r.phase in ("observing", "resetting")
        az, el = (HOME_AZ, HOME_EL) if committed else (r.az, r.el)
        states[v] = dict(t=r.available_at, pos=r.pos, az=az, el=el, continuation=r.continuation)
    return states


def plan_leg(state: Dict, alert: str, station: np.ndarray, target: np.ndarray,
             release: float) -> Tuple[float, List[Dict]]:
    continuation = state["continuation"]
    if (continuation is not None and continuation.target == alert
            and np.array_equal(continuation.station, station) and release <= state["t"]):
        return continuation.ready_at, continuation.events
    pos = state["pos"]
    tt = travel(pos, station)
    if not math.isfinite(tt):
        return INF, []
    t0 = max(state["t"], release)
    events = []
    reset = mc.slew_time(state["az"], state["el"], HOME_AZ, HOME_EL)
    if reset > EPS:
        events.append(dict(event="reset", t=t0, pos=pos.tolist(),
                           target=continuation.target, duration_s=reset, reason="reassigned"))
    dep = t0 + reset
    slew = mc.slew_time(HOME_AZ, HOME_EL, *terminal(station, target))
    arrive = dep + tt
    ready = arrive + slew
    events.extend([
        dict(event="depart", t=dep, pos=pos.tolist(), target=alert, station=station.tolist()),
        dict(event="arrive", t=arrive, pos=station.tolist(), target=alert),
        dict(event="pointing_done", t=ready, pos=station.tolist(), target=alert, slew_s=slew),
    ])
    return ready, events


def observation_events(alert: str, station: np.ndarray, target: np.ndarray, start: float) -> Tuple[float, List[Dict]]:
    pos = station.tolist()
    end = start + mc.OBS_DURATION
    reset = mc.slew_time(*terminal(station, target), HOME_AZ, HOME_EL)
    return end + reset, [
        dict(event="obs_start", t=start, pos=pos, target=alert),
        dict(event="obs_end", t=end, pos=pos, target=alert),
        dict(event="reset", t=end, pos=pos, target=alert, duration_s=reset),
    ]


def starts_from_events(timelines: Dict[str, List[Dict]], targets: Dict[str, np.ndarray]) -> Dict[str, float]:
    """仅有两个不同车辆同时到站且指向完成、站对合规的一次启动可计分。"""
    attempts = {a: [] for a in targets}
    for v, events in timelines.items():
        arrivals = {}
        pointed = {}
        for e in events:
            a = e["target"]
            kind = e["event"]
            if kind in ("depart", "reset"):
                arrivals.clear()
                pointed.clear()
            elif kind == "arrive":
                arrivals[a] = e
                pointed.pop(a, None)
            elif kind == "pointing_done" and a in arrivals and arrivals[a]["t"] <= e["t"]:
                pointed[a] = e["t"]
            elif kind == "obs_start":
                valid = (a in pointed and pointed[a] <= e["t"] + EPS
                         and arrivals[a]["pos"] == e["pos"])
                attempts[a].append((v, e["pos"], e["t"], valid))
    starts = {}
    for a, obs in attempts.items():
        if len(obs) != 2:
            continue
        (v1, p1, t1, ready1), (v2, p2, t2, ready2) = obs
        if (ready1 and ready2 and 0 <= t1 < WINDOW and 0 <= t2 < WINDOW
                and abs(t1 - t2) <= EPS and valid_station_pair([(v1, p1), (v2, p2)], targets[a])):
            starts[a] = t1
    return starts


def score(timelines: Dict[str, List[Dict]], targets: Dict[str, np.ndarray]) -> Dict:
    starts = starts_from_events(timelines, targets)
    k, n = len(starts), len(targets)
    return dict(k=k, N=n, eta=k / n, t_last=max(starts.values()) if k == n else WINDOW,
                starts={a: round(starts[a], 6) if a in starts else None for a in targets},
                timelines=timelines)


def evaluate_plan(plan: Plan, targets: Dict[str, np.ndarray], pending: Sequence[str],
                  record_execution: bool = False) -> Dict:
    """两种策略共用站对校验、车辆时序仿真和事件计分。"""
    state = initial_vehicle_states(plan.recovery)
    timelines = {v: list(events) for v, events in plan.prefix.items()}
    for v, r in plan.recovery.items():
        timelines[v].extend(r.committed_events)
    slots = {a: [] for a in pending}
    for v, route in plan.routes.items():
        if v in state:
            for a, p in route:
                if a in slots:
                    slots[a].append((v, p))
    remaining = [a for a in pending if valid_station_pair(slots[a], targets[a])]
    skipped = {a: ("no_assignment" if not slots[a] else "invalid_station_pair")
               for a in pending if a not in remaining}
    late_ready = {}
    continued = set()
    queues = {v: [a for a, _ in route if a in remaining] for v, route in plan.routes.items()}
    while remaining:
        possible = []
        for a in remaining:
            if all(queues[v][0] == a for v, _ in slots[a]):
                legs = [plan_leg(state[v], a, p, targets[a], plan.release[a]) for v, p in slots[a]]
                possible.append((max(ready for ready, _ in legs), a, legs))
        if not possible:
            skipped.update(dict.fromkeys(remaining, "blocked_by_route_order"))
            break
        start, a, legs = min(possible, key=lambda item: item[0])
        remaining.remove(a)
        if start >= WINDOW:
            skipped[a] = "joint_ready_after_window" if math.isfinite(start) else "unreachable_station"
            if math.isfinite(start):
                late_ready[a] = start
        for (v, p), (_, events) in zip(slots[a], legs):
            queues[v].pop(0)
            if start < WINDOW:
                if state[v]["continuation"] is not None and events is state[v]["continuation"].events:
                    continued.add(v)
                done, obs = observation_events(a, p, targets[a], start)
                timelines[v].extend(events + obs)
                state[v].update(t=done, pos=p, az=HOME_AZ, el=HOME_EL, continuation=None)
    result = score(timelines, targets)
    started = [s for s in result["starts"].values() if s is not None]
    result["metric"] = (-result["k"], result["t_last"], sum(started) / len(started) if started else WINDOW)
    result["final_states"] = state
    if record_execution:
        result["unstarted_tasks"] = skipped
        gaps = []
        for v, route in plan.routes.items():
            resume = plan.recovery[v].continuation if v in plan.recovery else None
            for a, p in route:
                if a in skipped:
                    record = dict(vehicle=v, target=a, station=p.tolist(),
                                  status="not_dispatched", reason=skipped[a])
                    if a in late_ready:
                        record["projected_joint_ready_s"] = late_ready[a]
                    gaps.append(record)
            if resume is not None and v not in continued:
                r = plan.recovery[v]
                gaps.append(dict(vehicle=v, target=resume.target, station=resume.station.tolist(),
                                 status="cancelled_after_dispatch", reason="frozen_leg_not_continued",
                                 t=r.time, pos=r.pos.tolist(), interrupted_phase=r.phase))
        result["unstarted_vehicle_tasks"] = gaps
    return result


def earliest_pair(alert: str, target: np.ndarray, candidates: Sequence[np.ndarray],
                  states: Dict, release: float) -> Optional[Tuple[float, List[Tuple[str, np.ndarray]]]]:
    options = []
    for v, state in states.items():
        stations = list(candidates)
        cont = state["continuation"]
        if cont is not None and cont.target == alert:
            stations.append(cont.station)
        for p in stations:
            ready, _ = plan_leg(state, alert, p, target, release)
            if math.isfinite(ready):
                options.append((ready, v, p))
    options.sort(key=lambda item: item[0])
    for i, (ready, v, p) in enumerate(options):
        for j in range(i):
            _, other, q = options[j]
            pair = [(other, q), (v, p)]
            if valid_station_pair(pair, target):
                return ready, pair
    return None


def initial_plan(pending: Sequence[str], targets: Dict[str, np.ndarray],
                 cand: Dict[str, List[np.ndarray]], recovery: Dict[str, ReplayState],
                 prefix: Dict[str, List[Dict]], release: Dict[str, float]) -> Plan:
    states = initial_vehicle_states(recovery)
    routes = {v: [] for v in VEH_NAMES}
    for a in pending:
        choice = earliest_pair(a, targets[a], cand[a][:100], states, release[a])
        if choice is None:
            continue
        start, pair = choice
        for v, p in pair:
            routes[v].append((a, p))
            done, _ = observation_events(a, p, targets[a], start)
            states[v].update(t=done, pos=p, az=HOME_AZ, el=HOME_EL, continuation=None)
    return Plan(routes, recovery, prefix, release)


def safe_near(candidates, p, k=35):
    """邻域排序前先按维度分桶，避免与二维网格点混算触发 math.dist 维度错误。"""
    pa = np.atleast_1d(np.asarray(p, float))
    good, bad = [], []
    for z in candidates:
        za = np.atleast_1d(np.asarray(z, float))
        if za.shape == pa.shape:
            good.append(z)
        else:
            bad.append(z)
    good.sort(key=lambda z: math.dist(z, p))
    return good[:k]



def optimize_plan(pending: Sequence[str], targets: Dict[str, np.ndarray],
                  cand: Dict[str, List[np.ndarray]], recovery: Dict[str, ReplayState],
                  prefix: Dict[str, List[Dict]], release: Dict[str, float],
                  iterations: int = 400, seed: int = 7,
                  initial_order: Optional[Sequence[str]] = None,
                  nearby_cache: Optional[Dict] = None) -> Tuple[Plan, Dict]:
    rng = np.random.default_rng(seed)
    cur = initial_plan(pending if initial_order is None else initial_order,
                       targets, cand, recovery, prefix, release)
    cur_res = evaluate_plan(cur, targets, pending)
    best, best_res = cur, cur_res
    T = 6.0
    if not any(cur.routes.values()):
        return best, best_res
    for _ in range(iterations):
        q = Plan({v: list(seq) for v, seq in cur.routes.items()}, recovery, prefix, release)
        if len(pending) >= 2 and rng.random() < 0.25:
            a1, a2 = [str(x) for x in rng.choice(pending, size=2, replace=False)]
            changed = {a1, a2}
            for v, route in q.routes.items():
                q.routes[v] = [(a2 if a == a1 else a1 if a == a2 else a, p) for a, p in route]
        else:
            movable = [(v, i, a, p) for v, seq in q.routes.items() for i, (a, p) in enumerate(seq)]
            v, i, a, p = movable[int(rng.integers(0, len(movable)))]
            changed = {a}
            r = rng.random()
            if r < 0.65:
                if nearby_cache is None:
                    near = safe_near(cand[a], p)
                else:
                    key = (a, float(p[0]), float(p[1]))
                    if key not in nearby_cache:
                        nearby_cache[key] = safe_near(cand[a], p)
                    near = nearby_cache[key]
                q.routes[v][i] = (a, near[int(rng.integers(0, len(near)))])
            elif r < 0.9:
                other = [u for u in recovery if u != v and not any(a == x for x, _ in q.routes[u])]
                if other:
                    u = str(rng.choice(other))
                    q.routes[v].pop(i)
                    q.routes[u].insert(int(rng.integers(0, len(q.routes[u]) + 1)), (a, p))
            else:
                z = np.clip(p + rng.normal(0, 1.5, 2), mc.R_VEH, 100 - mc.R_VEH)
                q.routes[v][i] = (a, z)
        if any(not valid_station_pair([(v, p) for v, route in q.routes.items()
                                       for a, p in route if a == alert], targets[alert])
               for alert in changed):
            continue
        res = evaluate_plan(q, targets, pending)
        cm, qm = cur_res["metric"], res["metric"]
        if qm < cm or (qm[0] == cm[0] and rng.random() < math.exp((cm[1] - qm[1]) / max(T, EPS))):
            cur, cur_res = q, res
            if qm < best_res["metric"]:
                best, best_res = q, res
        T *= 0.999
    return best, best_res


PORTFOLIO_SEED_OFFSETS = (0, 17, 53)
SEARCH_ITERATIONS = 400


def optimize_reschedule_portfolio(pending, targets, cand, recovery, prefix, release,
                                  iterations, seed, seed_offsets, *, diversify=False):
    """Share neighbor rankings across seeds for one scenario."""
    nearby_cache = {}
    orders = [list(pending)]
    if diversify and len(pending) > 1:
        orders.append(list(reversed(pending)))
        orders.append([*pending[1:], pending[0]] if len(pending) > 2 else list(pending))
    best_plan = None
    best_score = None
    for index, offset in enumerate(seed_offsets):
        plan, result = optimize_plan(pending, targets, cand, recovery, prefix, release,
                                     iterations=iterations, seed=seed + offset,
                                     initial_order=orders[index % len(orders)],
                                     nearby_cache=nearby_cache)
        score_key = result["metric"][:2]
        if (best_score is None or score_key[0] < best_score[0]
                or (score_key[0] == best_score[0] and score_key[1] < best_score[1] - EPS)):
            best_plan = plan
            best_score = score_key
    return best_plan


# ---------------------------------------------------------------- 单场景


def outage_progress_preserved(prefix: Dict[str, List[Dict]], timelines: Dict[str, List[Dict]],
                              targets: Dict[str, np.ndarray], recovery_time: float) -> bool:
    for v, events in timelines.items():
        if [e for e in events if e["event"] == "obs_start" and e["t"] < recovery_time] != [
                e for e in prefix[v] if e["event"] == "obs_start"]:
            return False
    preserved = starts_from_events(prefix, targets)
    actual = starts_from_events(timelines, targets)
    return all(a in actual and abs(actual[a] - start) <= EPS for a, start in preserved.items())


def simulate_scenario(sc: Scenario, new_cache: Dict[Tuple[float, float], List[np.ndarray]],
                      search_iterations: int, seed_offsets: Tuple[int, ...], *, diversify=False) -> Dict:
    targets = dict(TARGETS)
    cand = dict(BASE_CANDIDATES)
    if sc.theta is not None:
        key = (sc.theta, sc.radius)
        targets["N"] = new_target_xyz(*key)
        if key not in new_cache:
            new_cache[key] = make_candidates(targets["N"])
        cand["N"] = new_cache[key]

    common = dict(input=sc.input_record(), id=sc.sid, desc=sc.desc,
                  communication_time_caliber=dict(interval=[DISTURB_T, sc.t_rec], decision_time=sc.t_rec,
                                                   policy="new commands effective at recovery"))
    if sc.sid == "NO_DISTURBANCE":
        keep = score(copy.deepcopy(FROZEN_TIMELINES), targets)
        reschedule = copy.deepcopy(keep)
        return dict(**common, keep=keep, reschedule=reschedule,
                    verification=dict(
                        frozen_starts_match=keep["starts"] == FROZEN_STARTS,
                        frozen_timelines_match=keep["timelines"] == FROZEN_TIMELINES))

    prefix, all_states = replay_until(sc)
    recovery = {v: s for v, s in all_states.items() if v != sc.fail_vehicle}
    preserved = starts_from_events(prefix, targets)
    pending = [a for a in targets if a not in preserved]
    release = {a: sc.t_rec for a in pending}

    keep_routes = {v: [] for v in VEH_NAMES}
    for a in FROZEN["order"]:
        slots = FROZEN_SLOTS[a]
        if a in pending and all(v in recovery for v, _ in slots):
            for v, p in slots:
                keep_routes[v].append((a, p))
    keep_plan = Plan(keep_routes, recovery, prefix, release)
    keep = evaluate_plan(keep_plan, targets, pending)
    if "N" in pending:
        # 原任务按原车与原站继续，新增任务追加给最早可用的两车。
        free = keep["final_states"]
        chosen = sorted(free, key=lambda v: (free[v]["t"], v))[:2]
        pair = earliest_pair("N", targets["N"], cand["N"][:150], {v: free[v] for v in chosen}, sc.t_rec)
        if pair is not None:
            for v, p in pair[1]:
                keep_routes[v].append(("N", p))
            keep = evaluate_plan(keep_plan, targets, pending)

    common["reschedule_search"] = dict(seed=sc.search_seed, iterations=search_iterations,
                                       seed_offsets=list(seed_offsets),
                                       total_iterations=search_iterations * len(seed_offsets))
    rs_plan = optimize_reschedule_portfolio(pending, targets, cand, recovery, prefix, release,
                                           search_iterations, sc.search_seed, seed_offsets, diversify=diversify)
    keep = evaluate_plan(keep_plan, targets, pending, record_execution=True)
    reschedule = evaluate_plan(rs_plan, targets, pending, record_execution=True)
    verification = dict(
        no_task_redone_during_outage=all(
            outage_progress_preserved(prefix, result["timelines"], targets, sc.t_rec)
            for result in (keep, reschedule)),
    )
    if sc.fail_vehicle is not None:
        verification["failed_vehicle_inactive_after_exit"] = all(
            e["t"] < DISTURB_T for result in (keep, reschedule)
            for e in result["timelines"][sc.fail_vehicle])
    for result, plan in ((keep, keep_plan), (reschedule, rs_plan)):
        failed = sc.fail_vehicle
        if failed:
            r = all_states[failed]
            if r.target in pending:
                result["unstarted_vehicle_tasks"].append(dict(
                    vehicle=failed, target=r.target, status="withdrawn_after_dispatch",
                    reason="vehicle_failure", t=r.time, pos=r.pos.tolist(), interrupted_phase=r.phase))
            for a in pending:
                if result["unstarted_tasks"].get(a) == "no_assignment" and any(
                        v == failed for v, _ in FROZEN_SLOTS.get(a, [])):
                    result["unstarted_tasks"][a] = "original_vehicle_failed"
        horizon = {}
        for v, events in result["timelines"].items():
            if v == failed:
                horizon[v] = dict(phase="withdrawn", pos=all_states[v].pos.tolist())
                continue
            phase = "idle"
            pos = result["final_states"][v]["pos"].tolist()
            last = next((e for e in reversed(events) if e["t"] <= WINDOW), None)
            if last and last["event"] == "obs_start":
                phase = "observing"
            elif last and last["event"] == "reset" and last["t"] + last["duration_s"] > WINDOW:
                phase = "resetting"
            horizon[v] = dict(phase=phase, pos=pos)
        result["vehicle_state_at_60_s"] = horizon
        result.pop("metric")
        result.pop("final_states")
        result["routes"] = {v: [[a, p.tolist()] for a, p in seq] for v, seq in plan.routes.items()}

    recovery_states = {v: s.record() for v, s in all_states.items()}
    if sc.fail_vehicle is not None:
        failed_state = recovery_states[sc.fail_vehicle]
        failed_state.update(interrupted_phase=failed_state["phase"], phase="failed",
                            available_at=None, remaining_s=None)
    return dict(**common, completed_before_disturbance=[a for a, t in preserved.items() if t < DISTURB_T],
                preserved_starts={a: round(t, 6) for a, t in preserved.items()},
                pending=pending, available_vehicles=list(recovery), recovery_states=recovery_states,
                new_alert_candidates=len(cand.get("N", [])), keep=keep, reschedule=reschedule,
                verification=verification)


def verify_same_outage_run(formal: Dict, replay: Dict) -> None:
    for field in ("disturbance_time_s", "new_alert", "failed_vehicle", "communication_outage"):
        assert formal["input"][field] == replay["input"][field], f"重复回放输入不同: {field}"
    assert formal["reschedule_search"] == replay["reschedule_search"], "重复回放搜索参数不同"
    for policy in ("keep", "reschedule"):
        for field in ("starts", "t_last", "timelines", "routes", "unstarted_tasks",
                      "unstarted_vehicle_tasks", "vehicle_state_at_60_s"):
            assert formal[policy][field] == replay[policy][field], f"重复回放结果不同: {policy}.{field}"


if __name__ == "__main__":
    import sys

    sys.modules["problem4"] = sys.modules[__name__]
    from run_official_q4 import main

    main()
