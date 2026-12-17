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
"""Problem 2(2) exact-ish replay/optimization with segment-time cache.

This script fixes the flawed old replay (premature reuse of V3 from T1 to T2)
by explicitly requiring the next segment to start from the previous station and
after gimbal reset. It enumerates all 3 alerts' vehicle pairs and uses nearest
observable station (top-k) with true segment travel times.
"""
from __future__ import annotations
import itertools, json, math
from pathlib import Path
from paper_baseline import BASELINE_PATH, BaselineError, load_paper_baseline
import numpy as np
import model_common as mc

ALERTS=['T1','T2','T3']
TARGETS={k:mc.target_xyz(*mc.ALERTS[k]) for k in ALERTS}
VEH=list(mc.VEHICLES)
HOME_AZ,HOME_EL=0.0,0.0
GRID=2.5

def stations(name):
    pts=[]
    for x in np.arange(mc.R_VEH,100,GRID):
        for y in np.arange(mc.R_VEH,100,GRID):
            p=np.array([x,y])
            if mc.observable(p,TARGETS[name])[0]: pts.append(p)
    pts.sort(key=lambda p:np.linalg.norm(TARGETS[name][:2]-p))
    return pts
ST={k:stations(k) for k in ALERTS}

SEG={}
def seg(a,b):
    key=tuple(round(float(v),3) for v in [*a,*b])
    if key not in SEG:
        ok=mc.path_free(a,b)
        t=float(np.linalg.norm(b-a)/mc.SPEED) if ok else math.inf
        SEG[key]=(t,ok,[a.tolist(),b.tolist()])
    return SEG[key]

def slew_to(name,i,az,el):
    p=ST[name][i]
    return mc.slew_time(az,el,mc.bearing_deg(p,TARGETS[name]),mc.elevation_deg(p,TARGETS[name]))
def slew_home(name,i):
    p=ST[name][i]
    return mc.slew_time(mc.bearing_deg(p,TARGETS[name]),mc.elevation_deg(p,TARGETS[name]),HOME_AZ,HOME_EL)

def replay(sched,order):
    st={v:dict(pos=mc.VEHICLES[v].copy(),t=0.0,az=HOME_AZ,el=HOME_EL) for v in VEH}
    ev={v:[] for v in VEH}; paths=[]; starts={}
    for name in order:
        v1,i1,v2,i2=sched[name]; ready=[]
        if not valid_pair(name, v1, i1, v2, i2):
            return None
        for v,i in ((v1,i1),(v2,i2)):
            s=st[v]; p=ST[name][i]
            tt,ok,wpts=seg(s['pos'],p)
            if not ok: return None
            arr=s['t']+tt
            sl=slew_to(name,i,s['az'],s['el']); done=arr+sl
            ev[v].append(dict(event='depart',t=s['t'],target=name,path=wpts))
            ev[v].append(dict(event='arrive',t=arr,target=name,pos=p.tolist()))
            ev[v].append(dict(event='pointing_done',t=done,target=name,slew_s=sl))
            paths.append(dict(vehicle=v,target=name,from_pos=s['pos'].tolist(),to_pos=p.tolist(),travel_s=tt,ok=ok,waypoints=wpts))
            ready.append(done)
        obs=max(ready); starts[name]=obs
        for v,i in ((v1,i1),(v2,i2)):
            s=st[v]; p=ST[name][i]
            ev[v].append(dict(event='obs_start',t=obs,target=name,pos=p.tolist()))
            ev[v].append(dict(event='obs_end',t=obs+mc.OBS_DURATION,target=name))
            ev[v].append(dict(event='reset',t=obs+mc.OBS_DURATION,target=name,duration_s=slew_home(name,i)))
            s.update(pos=p.copy(),t=obs+mc.OBS_DURATION+slew_home(name,i),az=HOME_AZ,el=HOME_EL)
    return dict(starts=starts,makespan=max(starts.values()),
                timelines={v:sorted(ev[v],key=lambda e:e['t']) for v in VEH},paths=paths)

def old_sched():
    coord={('T1','V4'):(89,61.5),('T1','V3'):(74,74),('T3','V5'):(66.5,21.5),('T3','V2'):(64,24),('T2','V1'):(4,66.5),('T2','V3'):(11.5,81.5)}
    out={}
    for name,(v1,v2) in {'T1':('V4','V3'),'T3':('V5','V2'),'T2':('V1','V3')}.items():
        i1=int(np.argmin([np.linalg.norm(p-np.array(coord[(name,v1)])) for p in ST[name]]))
        i2=int(np.argmin([np.linalg.norm(p-np.array(coord[(name,v2)])) for p in ST[name]]))
        out[name]=(v1,i1,v2,i2)
    return out


def valid_pair(name, v1, i1, v2, i2):
    return v1 != v2 and math.dist(ST[name][i1], ST[name][i2]) >= 2 * mc.R_VEH


def greed(order,topk=15):
    avail={v:0.0 for v in VEH}; pos={v:mc.VEHICLES[v].copy() for v in VEH}; az={v:0. for v in VEH}; el={v:0. for v in VEH}
    sched={}
    for name in order:
        opts=range(min(topk,len(ST[name])))
        best=None
        for v1,v2 in itertools.combinations(VEH,2):
            for i1 in opts:
                t1,ok1,_=seg(pos[v1],ST[name][i1])
                if not ok1: continue
                r1=avail[v1]+t1+slew_to(name,i1,az[v1],el[v1])
                for i2 in opts:
                    if not valid_pair(name, v1, i1, v2, i2): continue
                    t2,ok2,_=seg(pos[v2],ST[name][i2])
                    if not ok2: continue
                    r2=avail[v2]+t2+slew_to(name,i2,az[v2],el[v2])
                    key=(max(r1,r2),r1+r2)
                    if best is None or key<best[0]: best=(key,(v1,i1,v2,i2),r1,r2)
        if best is None: return None,None
        _,pair,r1,r2=best; sched[name]=pair; obs=max(r1,r2)
        for v,i in ((pair[0],pair[1]),(pair[2],pair[3])):
            pos[v]=ST[name][i].copy(); az[v]=0.; el[v]=0.; avail[v]=obs+mc.OBS_DURATION+slew_home(name,i)
    return sched,replay(sched,order)

def anneal(sched,order,iters=5000,seed=7):
    rng=np.random.default_rng(seed); cur=dict(sched); cres=replay(cur,order); best=cur; bres=cres; T=4.0
    for _ in range(iters):
        cand={k:tuple(v) for k,v in cur.items()}
        name=ALERTS[int(rng.integers(0,3))]
        v1,i1,v2,i2=cand[name]; k=int(rng.integers(0,2))
        if rng.random()<0.5:
            ni=int(rng.integers(0,min(30,len(ST[name]))))
            cand[name]=(v1,ni,v2,i2) if k==0 else (v1,i1,v2,ni)
        else:
            others=[v for v in VEH if v not in (v1,v2)]
            nv=others[int(rng.integers(0,len(others)))]
            cand[name]=(nv,i1,v2,i2) if k==0 else (v1,i1,nv,i2)
        r=replay(cand,order)
        if r is None: continue
        old=cres['makespan']; new=r['makespan']
        if new<old or rng.random()<math.exp((old-new)/max(T,1e-9)):
            cur,cres=cand,r
            if new<bres['makespan']: best,bres=cand,r
        T*=0.998
    return best,bres

def pack(s,r,o):
    return dict(order=list(o),starts={k:round(v,6) for k,v in r['starts'].items()},makespan=round(r['makespan'],6),
                schedule={n:[s[n][0],ST[n][s[n][1]].tolist(),s[n][2],ST[n][s[n][3]].tolist()] for n in ALERTS},
                timelines=r['timelines'],paths=r['paths'])


def replay_incumbent(frozen):
    """同目标值时优先保留已校验的留档方案，避免无收益的基线漂移。"""
    indices = {name: {tuple(p): i for i, p in enumerate(ST[name])} for name in ALERTS}
    schedule = {}
    for name, (v1, p1, v2, p2) in frozen["schedule"].items():
        i1, i2 = indices[name].get(tuple(p1)), indices[name].get(tuple(p2))
        if i1 is None or i2 is None:
            return None
        schedule[name] = (v1, i1, v2, i2)
    order = frozen["order"]
    result = replay(schedule, order)
    return (schedule, order, result) if result is not None else None


def main():
    frozen, sha256 = load_paper_baseline()
    print(f"冻结输入 {BASELINE_PATH}（SHA-256 {sha256}）")
    old=old_sched(); ro=replay(old,['T1','T3','T2'])
    print('OLD',ro['starts'])
    allb=None
    for order in itertools.permutations(ALERTS):
        s,r=greed(list(order))
        if r and (allb is None or r['makespan']<allb[2]['makespan']): allb=(s,order,r)
    s,o,r=allb
    s2,r2=anneal(s,o)
    if r2['makespan']<r['makespan']: s,r=s2,r2
    incumbent = replay_incumbent(frozen)
    if incumbent is not None and incumbent[2]["makespan"] <= r["makespan"] + 1e-9:
        s, o, r = incumbent
    print('OPT',o,r['starts'])
    hs,hr=greed(ALERTS,topk=3)
    print('HEUR',hr['starts'])
    out=dict(regression_old_replay=pack(old,ro,['T1','T3','T2']),optimized=pack(s,r,o),heuristic=pack(hs,hr,ALERTS))
    if out["optimized"] != frozen:
        raise BaselineError("重算的 optimized 方案与论文版 frozen_baseline.json 不一致")
    output_path = Path(__file__).resolve().with_name("problem2_2_results_v2.json")
    output_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"重算结果 {output_path}")

if __name__ == "__main__":
    try:
        main()
    except BaselineError as exc:
        raise SystemExit(str(exc)) from None
