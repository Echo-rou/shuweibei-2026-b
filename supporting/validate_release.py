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
"""Verify the official snapshot and recompute its metrics from archived events."""
import hashlib
import json
from pathlib import Path

import problem4 as q4
from problem2_2_secondary_v3 import verify_independently
from run_official_q4 import POLICIES, summarize, verdict, verify_events

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_bytes())


def main():
    manifest=read("manifest.json")
    for name,expected in manifest["files"].items():
        actual=hashlib.sha256((ROOT/name).read_bytes()).hexdigest().upper()
        assert actual==expected, name
    nearest=read("problem2_2_official.json")
    q4_out=read("problem4_official.json")
    acceptance=read("independent_acceptance.json")
    assert nearest["frozen_sha256"]==q4_out["baseline_sha256"]==acceptance["baseline_sha256"]==q4.FROZEN_SHA256
    assert nearest["optimized"]==q4.FROZEN
    cert=read("q22_optimality.json")
    assert cert["verified_candidate"]==q4.FROZEN and 0<=cert["gap_s"]<4e-9
    assert nearest["vehicle_nearest"]["makespan"]==26.249965
    assert nearest["target_nearest"]["makespan"]==54.356447
    for key in ("optimized","vehicle_nearest","target_nearest"):
        assert verify_independently(nearest[key])==nearest["independent_geometry"][key]

    design=q4_out["scenarios"]
    verification=q4_out["verification_scenarios"]
    assert len(design)==62 and len(verification)==3
    traces=0
    cases={}
    for row in design+verification:
        assert row["id"] not in cases
        cases[row["id"]]=row
        for policy in POLICIES:
            traces+=verify_events(row,policy)
    assert traces==acceptance["individual_vehicle_timelines"]==975
    assert [r["id"] for r in design if r["input"]["failed_vehicle"] in ("V3","V5")]==acceptance["t1_partner_failure_cases"]
    assert len(acceptance["t1_partner_failure_cases"])==20
    for p in POLICIES:
        assert cases["NO_DISTURBANCE"][p]["timelines"]==q4.FROZEN["timelines"]
        assert cases["C_20_only"][p]==cases["VERIFY_C_20_ONLY"][p]
    scope=[r for r in design if r["input"]["communication_outage"][1]!=8]
    assert len(scope)==43
    assert dict(all=summarize(design),duration_check=summarize(scope))==q4_out["summaries"]==acceptance["summaries"]
    losses=[r for r in design if verdict(r["reschedule"],r["enhanced"])<0]
    assert [r["id"] for r in losses]==[r["id"] for r in acceptance["losses_against_enhanced"]]
    for row,loss in zip(losses,acceptance["losses_against_enhanced"],strict=True):
        rs,keep=row["reschedule"],row["enhanced"]
        assert rs["k"]==keep["k"]==rs["N"]==keep["N"]==loss["n"]
        assert loss["reschedule_last_s"]==rs["t_last"]>keep["t_last"]==loss["enhanced_last_s"]
    print("Verified manifest, three Q2(2) replays, 65 Q4 scenarios, all 975 vehicle timelines, and 11 time-only losses.")


if __name__=="__main__":
    main()
