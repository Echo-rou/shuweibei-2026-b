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
"""Full-grid Q2(2) candidate search and an assignment-enumeration lower bound."""
from itertools import combinations, permutations, product
import hashlib
import json
from pathlib import Path

import numpy as np

import model_common as mc
import problem2_2_v2b as q2
from problem2_2_secondary_v3 import verify_independently

ROOT = Path(__file__).resolve().parent
TASKS = tuple(q2.ALERTS)
VEHICLES = tuple(q2.VEH)
PAIRS = tuple(combinations(VEHICLES, 2))
GRID = {a: np.asarray(q2.ST[a]) for a in TASKS}
HOME = {a: np.array([q2.slew_home(a,i) for i in range(len(GRID[a]))]) for a in TASKS}
START = np.array([mc.VEHICLES[v] for v in VEHICLES])
ROUNDING_ALLOWANCE = 1e-8


def travel(a,b,clearance):
    """Pairwise straight-line duration. Optionally reject rectangle interiors."""
    dx = b[None,:,0]-a[:,None,0]
    dy = b[None,:,1]-a[:,None,1]
    dist = np.hypot(dx,dy)/mc.SPEED
    if not clearance:
        return dist
    for _,x1,x2,y1,y2,_ in mc.BUILDINGS:
        enter = np.zeros_like(dist)
        leave = np.ones_like(dist)
        overlaps = np.ones_like(dist,dtype=bool)
        for coordinate,delta,lo,hi in ((a[:,0],dx,x1-mc.R_VEH,x2+mc.R_VEH),
                                        (a[:,1],dy,y1-mc.R_VEH,y2+mc.R_VEH)):
            start=coordinate[:,None]
            stationary=delta==0
            overlaps &= ~stationary | ((lo<start)&(start<hi))
            delta=np.where(stationary,1,delta)
            edge1=(lo-start)/delta
            edge2=(hi-start)/delta
            np.maximum(enter,np.where(stationary,-np.inf,np.minimum(edge1,edge2)),out=enter)
            np.minimum(leave,np.where(stationary,np.inf,np.maximum(edge1,edge2)),out=leave)
        dist[overlaps & (leave>enter+1e-13)]=np.inf
    return dist


def partner_min(ready,points):
    """For every first station, earliest ready time of a compatible partner."""
    near = np.hypot(points[:,None,0]-points[None,:,0],points[:,None,1]-points[None,:,1]) < 3
    # Grid spacing is static. The first allowed station in stable ready order attains this minimum.
    order = np.argsort(ready, kind="stable")
    eligible=~near[:,order]
    indices=order[np.argmax(eligible,axis=1)]
    assert eligible.any(axis=1).all()
    return ready[indices],indices


def timing_data(clearance, integer_lower=False):
    ready={a:dict(zip(VEHICLES,travel(START,GRID[a],clearance)+HOME[a],strict=True)) for a in TASKS}
    transfers={(a,b):HOME[a][:,None]+5+travel(GRID[a],GRID[b],clearance)+HOME[b][None,:]
               for a,b in permutations(TASKS,2)}
    if integer_lower:
        assert not clearance
        def down_ns(values):
            return np.floor(values*1e9-1).astype(np.int64)
        ready={a:{v:down_ns(values) for v,values in group.items()} for a,group in ready.items()}
        transfers={leg:down_ns(values) for leg,values in transfers.items()}
    partners={(a,v):partner_min(ready[a][v],GRID[a]) for a in TASKS for v in VEHICLES}
    earliest_pairs={}
    for a in TASKS:
        for v,w in PAIRS:
            other,indices=partners[a,w]
            joint=np.maximum(ready[a][v],other)
            first=int(np.argmin(joint))
            earliest_pairs[a,v,w]=(float(joint[first]),first,int(indices[first]))
    return ready,transfers,partners,earliest_pairs


def search_one_reuse(clearance, integer_lower=False):
    """Exhaust the five-vehicle assignments and find the best station pair combination."""
    ready, transfers, partners, pair = timing_data(clearance,integer_lower)
    best = (float("inf"),None)
    structures=0
    for a,b,c in permutations(TASKS):
        pace = transfers[a,b]
        for reuse in VEHICLES:
            others = [v for v in VEHICLES if v!=reuse]
            for v,w in permutations(others,2):
                x,y = [z for z in others if z not in (v,w)]
                joint_a=np.maximum(ready[a][reuse],partners[a,v][0])
                joint_b=np.maximum(joint_a[:,None]+pace,partners[b,w][0][None,:])
                idx, jdx = np.unravel_index(np.argmin(joint_b),joint_b.shape)
                t_c,i_c,j_c=pair[c,x,y]
                value=max(float(joint_b[idx,jdx]),t_c)
                structures+=1
                if value<best[0]:
                    best=(value,({a:(reuse,int(idx),v,int(partners[a,v][1][idx])),
                                  b:(reuse,int(jdx),w,int(partners[b,w][1][jdx])),
                                  c:(x,i_c,y,j_c)}, (a,b,c)))
    return best,structures


def rigorous_relaxation():
    """All vehicle-pair assignments and task orders, with optimistic Euclidean paths."""
    ready, transitions, _, pair=timing_data(clearance=False)
    solo={}
    gap={a_b:float(m.min()) for a_b,m in transitions.items()}
    for v in VEHICLES:
        for n in (1,2,3):
            for chain in permutations(TASKS,n):
                costs=ready[chain[0]][v]
                for a,b in zip(chain,chain[1:]):
                    costs=(costs[:,None]+transitions[a,b]).min(axis=0)
                solo[v,chain]=float(costs.min())

    lower={i: float("inf") for i in (2,3,4,5)}
    count={i:0 for i in lower}
    best_structure={}
    for choices in product(PAIRS,repeat=3):
        assignment=dict(zip(TASKS,choices,strict=True))
        active=len(set().union(*map(set,choices)))
        for order in permutations(TASKS):
            chain={v:[] for v in VEHICLES}
            t={}
            for task in order:
                v,w=assignment[task]
                bound=pair[task,v,w][0]
                for z in (v,w):
                    prefix=chain[z]
                    if prefix:
                        prev=prefix[-1]
                        bound=max(bound,t[prev]+gap[prev,task])
                    prefix.append(task)
                    bound=max(bound,solo[z,tuple(prefix)])
                t[task]=bound
            value=max(t.values())
            count[active]+=1
            if value<lower[active]:
                lower[active]=value
                best_structure[active]=dict(order=order,assignment=assignment,relaxed_starts=t)
    assert sum(count.values())==6000
    return lower,count,best_structure


def main():
    original=(ROOT/"historical"/"frozen_baseline_36s.json").read_bytes()
    sha=hashlib.sha256(original).hexdigest().upper()
    assert sha=="1ADF9E4DC7B70A35999791FE9D79B95CAD9812A82AFD88F317F27F12B2F4B9AB"
    frozen=json.loads(original)
    lower,counts,structures=rigorous_relaxation()
    (one_reuse_lower, _), relaxed_n = search_one_reuse(clearance=False)
    (bound,(schedule,order)),n=search_one_reuse(clearance=True)
    assert n==relaxed_n
    lower[5]=max(lower[5],one_reuse_lower)
    raw=q2.replay(schedule,order)
    assert raw is not None and abs(raw["makespan"]-bound)<1e-9
    result=q2.pack(schedule,raw,order)
    geometry=verify_independently(result)
    assert all(10<=r["intersection_angle_deg"]<=170 for r in geometry.values())
    (integer_lower, _), integer_n=search_one_reuse(clearance=False,integer_lower=True)
    assert n==integer_n and integer_lower <= one_reuse_lower*1e9
    safe_lower=min(integer_lower/1e9, *(lower[k]-ROUNDING_ALLOWANCE for k in (2,3,4)))
    exact_current=raw["makespan"]
    assert 10.83512<safe_lower<=exact_current<=10.835121<=36
    out=dict(frozen_sha256=sha,grid_sizes={a:len(GRID[a]) for a in TASKS},
             previous_upper_bound_s=frozen["makespan"],threshold_s=36,threshold_verdict="feasible",
             verified_candidate=result,candidate_exact_upper_s=exact_current,
             one_reuse_structures=n,lower_by_active_vehicle_count_s=lower, one_reuse_euclidean_lower_s=one_reuse_lower,
             relaxed_structures_by_count=structures,structure_counts=counts,
             integer_five_vehicle_lower_ns=int(integer_lower),
             conservative_lower_bound_s=safe_lower,gap_s=exact_current-safe_lower,
             threshold_tests={"36.0":"feasible","10.83512":"infeasible by lower bound",
                              "10.835121":"feasible by verified schedule"},
             verification=geometry)
    (ROOT/"q22_optimality.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print("36 s feasible:",result["starts"],result["schedule"],geometry,flush=True)
    print("Global model lower bounds by fleet count:",lower, "structures",counts,flush=True)
    print("Conservative lower:", safe_lower, "upper:",exact_current, "gap:",out["gap_s"],flush=True)


if __name__=="__main__":
    main()
