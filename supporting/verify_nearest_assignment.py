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
"""Run reproducible nearest-assignment comparisons on the full-grid model."""
from itertools import combinations
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

import model_common as mc
import problem2_2_v2b as q2
from paper_baseline import load_paper_baseline
from problem2_2_secondary_v3 import verify_independently
from q22_optimality import GRID, HOME, travel

ROOT = Path(__file__).resolve().parent
ORDER = tuple(q2.ALERTS)


def straight_segment(a,b):
    t=float(travel(np.array([a]),np.array([b]),clearance=True)[0,0])
    return t,math.isfinite(t),[a.tolist(),b.tolist()]


def angle_matrix(alert):
    directions=q2.TARGETS[alert][:2]-GRID[alert]
    bearings=np.degrees(np.arctan2(directions[:,1],directions[:,0]))
    return np.abs((bearings[:,None]-bearings[None,:]+180)%360-180)


def valid_station_pairs(alert):
    pts=GRID[alert]
    sep=np.hypot(pts[:,None,0]-pts[None,:,0],pts[:,None,1]-pts[None,:,1])
    angles=angle_matrix(alert)
    return (sep>=3)&(angles>=10)&(angles<=170)


def vehicle_nearest(pairs):
    """For each alert, minimize max drive length, then total length and joint readiness."""
    positions={v:mc.VEHICLES[v].copy() for v in q2.VEH}
    available=dict.fromkeys(positions,0.0)
    solution={}
    for alert in ORDER:
        pts=GRID[alert]
        durations=travel(np.array(list(positions.values())),pts,clearance=True)
        duration_by_v=dict(zip(positions,durations,strict=True))
        best=None
        for v,w in combinations(q2.VEH,2):
            d1,d2=duration_by_v[v],duration_by_v[w]
            maximum=np.where(pairs[alert],np.maximum(d1[:,None],d2[None,:]),np.inf)
            cap=float(maximum.min())
            if not math.isfinite(cap):
                continue
            both=np.where(maximum==cap,d1[:,None]+d2[None,:],np.inf)
            total=float(both.min())
            ready=np.where(both==total,np.maximum((available[v]+d1+HOME[alert])[:,None],
                                                  (available[w]+d2+HOME[alert])[None,:]),np.inf)
            i,j=np.unravel_index(np.argmin(ready),ready.shape)
            key=(cap,total,float(ready[i,j]),v,w,int(i),int(j))
            if best is None or key<best:
                best=key
        assert best is not None
        _,_,start,v,w,i,j=best
        solution[alert]=(v,i,w,j)
        for vehicle,index in ((v,i),(w,j)):
            positions[vehicle]=pts[index]
            available[vehicle]=start+5+HOME[alert][index]
    return solution


def main():
    full,sha=load_paper_baseline()
    pairs={a:valid_station_pairs(a) for a in ORDER}
    with patch.object(q2,"seg",straight_segment), patch.object(q2,"valid_pair",
           lambda a,v,i,w,j: v!=w and pairs[a][i,j]):
        schedule,order,replayed=q2.replay_incumbent(full)
        verified=q2.pack(schedule,replayed,order)
        assert verified["schedule"]==full["schedule"] and verified["starts"]==full["starts"]
        near=vehicle_nearest(pairs)
        vehicle_baseline=q2.pack(near,q2.replay(near,ORDER),ORDER)
        old,legacy=q2.greed(ORDER,topk=3)
        target_baseline=q2.pack(old,legacy,ORDER)
    checks={key:verify_independently(plan) for key,plan in
            (("vehicle_nearest",vehicle_baseline),("target_nearest",target_baseline),("optimized",full))}
    result=dict(frozen_sha256=sha,grid_sizes={a:len(GRID[a]) for a in ORDER},order=ORDER,optimized=full,
                vehicle_nearest=vehicle_baseline,target_nearest=target_baseline,independent_geometry=checks)
    (ROOT/"problem2_2_official.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf8")
    for label in ("optimized","vehicle_nearest","target_nearest"):
        print(label, result[label]["starts"],result[label]["makespan"],flush=True)


if __name__=="__main__":
    main()
