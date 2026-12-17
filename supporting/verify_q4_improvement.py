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
"""Verify scores from exported events and compare all matched Q4 design cases."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from model_common import ALERTS, BUILDINGS

ROOT = Path(__file__).resolve().parent
EPS = 1e-9


def load(path):
    return json.loads((ROOT / path).read_bytes())


def target_xyz(parameters):
    bearing, radius, height = parameters
    az = math.radians(bearing)
    return 50 + radius * math.cos(az), 50 + radius * math.sin(az), height


def check_station(point, target):
    x, y = point
    assert 1.5 - EPS <= x <= 98.5 + EPS and 1.5 - EPS <= y <= 98.5 + EPS
    tx, ty, tz = target
    delta = [tx - x, ty - y, tz - 2]
    elevation = math.degrees(math.atan2(delta[2], math.hypot(*delta[:2])))
    assert -10 - EPS <= elevation <= 80 + EPS
    for _, x1, x2, y1, y2, height in BUILDINGS:
        assert not (x1 - 1.5 < x < x2 + 1.5 and y1 - 1.5 < y < y2 + 1.5)
        origin = (x, y, 2)
        bounds = ((x1, x2), (y1, y2), (0, height))
        faces = [0., 1.]
        for start, change, interval in zip(origin, delta, bounds):
            if change:
                faces.extend(t for edge in interval if 0 <= (t := (edge - start) / change) <= 1)
        for t in faces:
            assert not all(lo - EPS <= start + t * change <= hi + EPS
                           for start, change, (lo, hi) in zip(origin, delta, bounds))


def independent_score(row, policy):
    result = row[policy]
    inputs = row["input"]
    targets = {alert: target_xyz(params) for alert, params in ALERTS.items()}
    if extra := inputs["new_alert"]:
        targets["N"] = target_xyz((extra["theta_deg"], extra["R_m"], extra["H_m"]))
    observations = defaultdict(list)
    for vehicle, events in result["timelines"].items():
        if vehicle == inputs["failed_vehicle"]:
            assert all(event["t"] < 5 for event in events)
        for index, event in enumerate(events):
            if event["event"] != "obs_start":
                continue
            alert, t, pos = event["target"], event["t"], event["pos"]
            assert 0 <= t < 60
            check_station(pos, targets[alert])
            earlier = events[:index]
            last = next(e for e in reversed(earlier) if e["event"] in
                        ("depart", "reset", "arrive", "pointing_done"))
            assert last["event"] == "pointing_done" and last["target"] == alert
            arrival = next(e for e in reversed(earlier) if e["event"] in ("arrive", "depart", "reset"))
            assert arrival["event"] == "arrive" and arrival["target"] == alert and arrival["pos"] == pos
            assert arrival["t"] <= last["t"] + EPS and last["t"] <= t + EPS
            observations[alert].append((vehicle, t, pos))
    starts = {}
    for alert, pair in observations.items():
        (v, t, p), (w, u, q) = pair
        assert v != w and abs(t - u) <= EPS and math.dist(p, q) >= 3 - EPS
        tx, ty, _ = targets[alert]
        ax, ay = tx - p[0], ty - p[1]
        bx, by = tx - q[0], ty - q[1]
        angle = math.degrees(math.atan2(abs(ax * by - ay * bx), ax * bx + ay * by))
        assert 10 - EPS <= angle <= 170 + EPS
        starts[alert] = t
    k, n = len(starts), len(targets)
    last = max(starts.values()) if k == n else 60.
    rounded = {a: round(starts[a], 6) if a in starts else None for a in targets}
    assert result["starts"] == rounded and (result["k"], result["N"], result["eta"]) == (k, n, k / n)
    assert abs(result["t_last"] - last) <= EPS
    if row["id"] != "NO_DISTURBANCE":
        rec = inputs["communication_outage"][1]
        preserved = {a: round(t, 6) for a, t in starts.items() if t < rec}
        assert preserved == row["preserved_starts"]


def compare(a, b):
    assert a["N"] == b["N"]
    gap = a["k"] - b["k"]
    if gap:
        return 1 if gap > 0 else -1
    gap = b["t_last"] - a["t_last"]
    return 0 if abs(gap) <= EPS else (1 if gap > 0 else -1)


def outcomes(verdicts):
    counts = Counter(verdicts)
    return [counts[1], counts[-1], counts[0]]


def stats(rows):
    decisions = [compare(row["reschedule"], row["keep"]) for row in rows]
    eta_better = sum(row["reschedule"]["k"] > row["keep"]["k"] for row in rows)
    return dict(n=len(rows), rs_vs_keep=outcomes(decisions), completion_wins=eta_better,
                time_only_wins=decisions.count(1) - eta_better,
                avg_eta_rs=mean(row["reschedule"]["eta"] for row in rows),
                avg_eta_keep=mean(row["keep"]["eta"] for row in rows),
                avg_tlast_rs=mean(row["reschedule"]["t_last"] for row in rows))


def stats_match(output, reported):
    assert output["n"] == reported["n_scenarios"]
    assert output["rs_vs_keep"] == [reported[key] for key in ("strict_better", "worse", "tied")]
    assert output["completion_wins"] == reported["eta_better"]
    assert output["time_only_wins"] == reported["time_only_better"]
    assert math.isclose(output["avg_eta_rs"], reported["avg_eta_rs"], abs_tol=EPS)
    assert math.isclose(output["avg_eta_keep"], reported["avg_eta_keep"], abs_tol=EPS)


def paired(trial, ref):
    verdicts = [compare(a["reschedule"], b["reschedule"]) for a, b in zip(trial, ref, strict=True)]
    return outcomes(verdicts)


def main():
    reports = {
        "original_400": load("problem4_original_results.json"),
        "single_seed_1200": load("control/problem4_results.json"),
        "portfolio_1200": load("problem4_results.json"),
    }
    old, single, portfolio = reports.values()
    frozen = load("frozen_baseline.json")
    sha = hashlib.sha256((ROOT / "frozen_baseline.json").read_bytes()).hexdigest().upper()
    for name, report in reports.items():
        assert report["baseline"] == old["baseline"] and report["baseline"]["sha256"] == sha
        rows, verification = report["scenarios"], report["verification_scenarios"]
        assert len(rows) == 62 and len(verification) == 3
        row_by_id = {row["id"]: row for row in rows + verification}
        assert len(row_by_id) == 65
        for row in row_by_id.values():
            assert all(row["verification"].values())
            for policy in ("keep", "reschedule"):
                try:
                    independent_score(row, policy)
                except (AssertionError, ValueError, StopIteration) as exc:
                    raise AssertionError(f"{name} {row['id']} {policy}") from exc
        for policy in ("keep", "reschedule"):
            no_outage = row_by_id["NO_DISTURBANCE"][policy]
            assert no_outage["starts"] == frozen["starts"] and no_outage["timelines"] == frozen["timelines"]
            assert row_by_id["C_20_only"][policy] == row_by_id["VERIFY_C_20_ONLY"][policy]

    for a, b, c in zip(*(h["scenarios"] + h["verification_scenarios"] for h in reports.values()), strict=True):
        for field in ("id", "input", "communication_time_caliber", "keep", "recovery_states", "preserved_starts"):
            assert a.get(field) == b.get(field) == c.get(field)
        if a["id"] == "NO_DISTURBANCE":
            continue
        seed = a["reschedule_search"]["seed"]
        assert a["reschedule_search"] == dict(seed=seed, iterations=400)
        assert b["reschedule_search"] == dict(seed=seed, iterations=1200, total_iterations=1200, seed_offsets=[0])
        assert c["reschedule_search"] == dict(seed=seed, iterations=400, total_iterations=1200, seed_offsets=[0, 17, 53])
        assert compare(c["reschedule"], a["reschedule"]) >= 0
        assert compare(b["reschedule"], a["reschedule"]) >= 0

    indices = []
    for i, row in enumerate(old["scenarios"]):
        start, rec = row["input"]["communication_outage"]
        assert start == 5 and 5 <= rec <= 30
        if rec == start or rec - start >= 5:
            indices.append(i)
    assert len(indices) == 43

    results = {}
    for name, selection, scope in (
        ("all_62", list(range(62)), "all_design_scenarios"),
        ("duration_check_43", indices, "without_short_outages"),
    ):
        subset = {key: [report["scenarios"][i] for i in selection] for key, report in reports.items()}
        old_rows, single_rows, portfolio_rows = subset.values()
        metrics = {key: stats(rows) for key, rows in subset.items()}
        for key, metric in metrics.items():
            stats_match(metric, reports[key]["time_sensitivity"][scope])
        metrics["portfolio_vs_original"] = paired(portfolio_rows, old_rows)
        metrics["single_seed_vs_original"] = paired(single_rows, old_rows)
        metrics["portfolio_vs_single_seed"] = paired(portfolio_rows, single_rows)
        results[name] = metrics

    recovered = []
    for a, b in zip(old["scenarios"], portfolio["scenarios"], strict=True):
        before, after = a["reschedule"], b["reschedule"]
        if after["k"] > before["k"]:
            alerts = {key: t for key, t in after["starts"].items() if t is not None and before["starts"][key] is None}
            recovered.append(dict(id=b["id"], before=before["k"], after=after["k"],
                                  recovered_alerts=alerts, final_last=after["t_last"]))
    results["regained_alerts"] = recovered
    results["frozen_sha256"] = sha
    results["independently_checked_policy_scenarios"] = len(reports) * 65 * 2
    (ROOT / "q4_paired_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
