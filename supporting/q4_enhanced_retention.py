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
"""Compare the archived retention, all-pairs retention and archived rescheduling."""

import numpy as np

import problem4 as q4
from verify_q4_improvement import compare, independent_score



def evaluate_alternative(archived, spec, station_cache):
    for policy in ("keep","reschedule"):
        independent_score(archived,policy)
    keep = archived["keep"]
    if spec.theta is None:
        return keep, None
    prefix, recovery = q4.replay_until(spec)
    if spec.fail_vehicle:
        recovery.pop(spec.fail_vehicle)
    targets = dict(q4.TARGETS, N=q4.new_target_xyz(spec.theta,spec.radius))
    key = spec.theta,spec.radius
    if key not in station_cache:
        station_cache[key] = q4.make_candidates(targets["N"])[:150]
    pending = [a for a in targets if a not in archived["preserved_starts"]]
    routes = {v:[(a,np.asarray(p,dtype=float)) for a,p in path if a!="N"] for v,path in keep["routes"].items()}
    plan = q4.Plan(routes,recovery,prefix,dict.fromkeys(pending,spec.t_rec))

    # Rebuild the same original task plan, then change only which vehicles append N.
    fixed = q4.evaluate_plan(plan,targets,pending)
    free = fixed["final_states"]
    old_pair=sorted(free,key=lambda v:(free[v]["t"],v))[:2]
    old_choice=q4.earliest_pair("N",targets["N"],station_cache[key],
                                {v:free[v] for v in old_pair},spec.t_rec)
    best=q4.earliest_pair("N",targets["N"],station_cache[key],free,spec.t_rec)
    old_from_replay=old_choice[0] if old_choice else None
    assert keep["starts"]["N"] == (round(old_from_replay,6) if old_from_replay is not None and old_from_replay<60 else None)
    if best:
        for v,p in best[1]:
            routes[v].append(("N",p))
    refreshed=q4.evaluate_plan(plan,targets,pending,record_execution=True)
    for key in ("metric","final_states"):
        refreshed.pop(key)
    refreshed["routes"]={v:[[a,p.tolist()] for a,p in path] for v,path in routes.items()}
    def original_events(events):
        # A reset required by dispatching N can still carry the interrupted task's label.
        return [e for e in events if e["target"]!="N"
                and not (e["event"]=="reset" and e.get("reason")=="reassigned")]

    for v,events in keep["timelines"].items():
        assert [leg for leg in keep["routes"][v] if leg[0]!="N"] == [
            leg for leg in refreshed["routes"][v] if leg[0]!="N"]
        assert original_events(events) == original_events(refreshed["timelines"][v]), (
            archived["id"],v,original_events(events),original_events(refreshed["timelines"][v]))
    for a in ("T1","T2","T3"):
        assert keep["starts"][a] == refreshed["starts"][a]
    assert compare(refreshed,keep) >= 0
    independent_score(dict(archived,enhanced=refreshed),"enhanced")
    detail=dict(old_pair=old_pair, old_ready_s=old_from_replay,
                enhanced_pair=[v for v,_ in best[1]] if best else [],
                enhanced_ready_s=best[0] if best else None,
                eligible_vehicles=len(free))
    return refreshed,detail


