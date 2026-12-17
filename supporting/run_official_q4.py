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
"""Generate all Q4 scenarios from the locked full-grid input and audit the events."""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean

import problem4 as q4
from problem2_2_secondary_v3 import verify_independently
from q4_enhanced_retention import evaluate_alternative
from verify_q4_improvement import independent_score

ROOT = Path(__file__).resolve().parent
POLICIES = ("keep","enhanced","reschedule")
TOL = 1e-9


def verify_events(row, policy):
    independent_score(row,policy)
    timeline=row[policy]["timelines"]
    failed=row["input"]["failed_vehicle"]
    anchored=q4.FROZEN_STARTS["T1"]
    for vehicle,events in timeline.items():
        for event in events:
            if event["event"]!="obs_start":
                continue
            end=event["t"]+5.0
            ends=[e["t"] for e in events if e["target"]==event["target"] and e["event"]=="obs_end"]
            if vehicle==failed and end>=5:
                assert not ends
            else:
                assert len(ends)==1 and math.isclose(ends[0],end,abs_tol=TOL)
    assert row[policy]["starts"]["T1"]==anchored
    if row["id"]!="NO_DISTURBANCE":
        assert row["completed_before_disturbance"]==["T1"]
        assert row["preserved_starts"]["T1"]==anchored
    return len(timeline)


def verdict(a,b):
    assert a["N"]==b["N"]
    k=a["k"]-b["k"]
    if k:
        return 1 if k>0 else -1
    t=b["t_last"]-a["t_last"]
    if abs(t)<=TOL:
        return 0
    return 1 if t>0 else -1


def summarize(rows):
    def counts(first,second):
        c=Counter(verdict(r[first],r[second]) for r in rows)
        return [c[1],c[-1],c[0]]
    return dict(n=len(rows),
                means={p:mean(r[p]["eta"] for r in rows) for p in POLICIES},
                mean_latest_s={p:mean(r[p]["t_last"] for r in rows) for p in POLICIES},
                reschedule_vs_keep=counts("reschedule","keep"),
                reschedule_vs_enhanced=counts("reschedule","enhanced"),
                enhanced_vs_keep=counts("enhanced","keep"))


def main():
    source=q4.BASELINE_PATH
    assert source.name=="frozen_baseline_full_grid.json"
    assert q4.FROZEN_STARTS["T1"]<5.0
    verify_independently(q4.FROZEN)
    design, verification=[],[]
    cache, station_cache={},{}
    traces=0
    for scenario in q4.build_scenarios():
        row=q4.simulate_scenario(scenario,cache,400,(0,))
        enhanced,info=evaluate_alternative(row,scenario,station_cache)
        row.update(enhanced=enhanced,pair_choices=info)
        assert all(row["verification"].values())
        for policy in POLICIES:
            traces+=verify_events(row,policy)
        if scenario.sid=="NO_DISTURBANCE" or scenario.sid.startswith("VERIFY_"):
            verification.append(row)
        else:
            design.append(row)
            if len(design)%10==0:
                print("Generated formal scenarios:",len(design),flush=True)

    assert len(design)==62 and len(verification)==3
    scope=[r for r in design if r["input"]["communication_outage"][1]!=8]
    assert len(scope)==43
    rows={r["id"]:r for r in design+verification}
    assert len(rows)==65
    q4.verify_same_outage_run(rows["C_20_only"],rows["VERIFY_C_20_ONLY"])
    for policy in POLICIES:
        assert rows["NO_DISTURBANCE"][policy]["timelines"]==q4.FROZEN["timelines"]
        assert rows["C_20_only"][policy] == rows["VERIFY_C_20_ONLY"][policy]

    precut_failures=[r for r in design if r["input"]["failed_vehicle"] in ("V3","V5")]
    assert len(precut_failures)==20
    for row in precut_failures:
        failed=row["input"]["failed_vehicle"]
        for p in POLICIES:
            timestamps=[e["t"] for e in row[p]["timelines"][failed]]
            assert timestamps and max(timestamps)<5.0

    losses=[]
    for row in design:
        rs,keep=row["reschedule"],row["enhanced"]
        if verdict(rs,keep)==-1:
            assert rs["k"]==keep["k"]==rs["N"]==keep["N"]
            losses.append(dict(id=row["id"],recovery_s=row["input"]["communication_outage"][1],
                               n=rs["N"],reschedule_last_s=rs["t_last"],
                               enhanced_last_s=keep["t_last"],delay_s=rs["t_last"]-keep["t_last"]))
    assert len(losses)==11 and sum(r["recovery_s"]!=8 for r in losses)==5
    summaries=dict(all=summarize(design),duration_check=summarize(scope))
    assert summaries["all"]["reschedule_vs_enhanced"]==[49,11,2]
    assert summaries["duration_check"]["reschedule_vs_enhanced"]==[36,5,2]
    output=dict(baseline_sha256=q4.FROZEN_SHA256,baseline_file=source.name,
                nominal_starts=q4.FROZEN_STARTS,iterations_per_seed=400,station_cap=150,
                scenarios=design,verification_scenarios=verification,summaries=summaries)
    acceptance=dict(baseline_sha256=q4.FROZEN_SHA256,formal_cases=len(design),
                    verification_cases=len(verification),policy_scenario_timelines=3*(len(design)+len(verification)),
                    individual_vehicle_timelines=traces,t1_partner_failure_cases=[r["id"] for r in precut_failures],
                    no_disturbance_exact=True,duplicate_replay_exact=True,losses_against_enhanced=losses,
                    summaries=summaries)
    for name,payload in (("problem4_official.json",output),("independent_acceptance.json",acceptance)):
        (ROOT/name).write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
    print(json.dumps(acceptance,indent=2,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
