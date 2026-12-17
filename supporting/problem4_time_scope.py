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
"""Time conventions and aggregate scoring for the fixed disturbance scenarios."""
from statistics import mean

TIME_TOLERANCE = 1e-9


def outage_timing(row):
    start, recovery = row["input"]["communication_outage"]
    if start != 5:
        raise ValueError(f"Expected disturbance at 5 s: {row['id']}")
    return recovery, recovery - start


def time_scope(row):
    recovery, duration = outage_timing(row)
    if duration == 0:
        return "no_outage"
    if not 5 < recovery <= 30 or not 0 < duration <= 25:
        raise ValueError(f"Outage is outside the stated time interval: {row['id']}")
    return "short_outage" if duration < 5 else "other_outage"


def compare_strategies(row):
    rs, keep = row["reschedule"], row["keep"]
    if rs["k"] != keep["k"]:
        return 1 if rs["k"] > keep["k"] else -1
    gain = keep["t_last"] - rs["t_last"]
    return 0 if abs(gain) <= TIME_TOLERANCE else (1 if gain > 0 else -1)


def summarize(rows):
    verdicts = [compare_strategies(row) for row in rows]
    eta_wins = sum(row["reschedule"]["k"] > row["keep"]["k"] for row in rows)
    return {
        "n_scenarios": len(rows),
        "strict_better": verdicts.count(1),
        "worse": verdicts.count(-1),
        "tied": verdicts.count(0),
        "eta_better": eta_wins,
        "time_only_better": verdicts.count(1) - eta_wins,
        "avg_eta_rs": mean(row["reschedule"]["eta"] for row in rows),
        "avg_eta_keep": mean(row["keep"]["eta"] for row in rows),
    }


def time_sensitivity(rows):
    restricted = [row for row in rows if time_scope(row) != "short_outage"]
    return {
        "all_design_scenarios": summarize(rows),
        "without_short_outages": summarize(restricted),
        "no_outage_controls": summarize([row for row in rows if time_scope(row) == "no_outage"]),
        "excluded_in_short_outage_check": [row["id"] for row in rows if time_scope(row) == "short_outage"],
    }


def chinese_scope_table(data):
    lines = ["| 统计口径 | 场景数 | 重调度胜 / 负 / 平 | 平均完成比例（重调度 / 保留） |",
             "|---|---:|---:|---:|"]
    for label, key in (("按恢复时刻解读（全部正式场景）", "all_design_scenarios"),
                       ("同时满足题面时长范围的子集", "without_short_outages"),
                       ("其中无中断对照", "no_outage_controls")):
        s = data[key]
        lines.append(f"| {label} | {s['n_scenarios']} | {s['strict_better']} / {s['worse']} / {s['tied']} | "
                     f"{s['avg_eta_rs']:.2%} / {s['avg_eta_keep']:.2%} |")
    return "\n".join(lines)

