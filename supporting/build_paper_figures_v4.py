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
from pathlib import Path
import json
import collections
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import model_common as mc
from problem3_nonlinear import prob_nonlinear_fast
from problem4_time_scope import outage_timing
from build_word_manuscript_v4 import verdict

R=Path(__file__).resolve().parent
F=R/"paper_figures"
F.mkdir(exist_ok=True)
def load(name): return json.loads((R/name).read_bytes())
BLUE="#274e70"; TEAL="#177a76"; GOLD="#ad6c25"; GREY="#738291"
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":"#243746",
                     "figure.facecolor":"white","axes.edgecolor":"#8e9da8", "savefig.bbox":"tight"})
def save(fig,name):
    fig.savefig(F/(name+".png"),dpi=200,pad_inches=.14)
    plt.close(fig)
b=load("frozen_baseline_full_grid.json")
r=load("problem2_1_results.json")
fig,ax=plt.subplots(figsize=(6.5,4.8))
for n,x0,x1,y0,y1,h in mc.BUILDINGS:
    ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor="#d5dce1",edgecolor=GREY))
    ax.text((x0+x1)/2,(y0+y1)/2,n,ha="center",va="center")
for v,p in mc.VEHICLES.items():
    ax.plot(*p,"s",color=BLUE)
    ax.text(p[0]+1.5,p[1],v,fontsize=9)
for n,target in mc.ALERTS.items():
    p=mc.target_xyz(*target)[:2]
    ax.plot(*p,"^",color=GOLD)
    ax.text(p[0]+1.6,p[1]+.8,n,fontsize=9)
ax.set(xlim=(0,100),ylim=(0,100),xlabel="East (m)",ylabel="North (m)",aspect="equal")
save(fig,"site")
fig,ax=plt.subplots(figsize=(6.6,4.3))
target=mc.target_xyz(*mc.ALERTS["T2"])[:2]
ax.plot(*target,"*",color=GOLD,ms=13,label="T2 projection")
for style,key,color in (("-","case_A",TEAL),("--","case_B",BLUE)):
    for i in (1,2):
        p=r[key][f"station{i}"]
        start=mc.VEHICLES[p["vehicle"]]
        ax.plot(*np.array([start,p["xy"]]).T,style,color=color,label=("Case "+key[-1]+" route" if i==1 else None))
        ax.plot(*p["xy"],"o",color=color)
        ax.plot(*np.array([target,p["xy"]]).T,":",color=color,alpha=.7)
for name,x0,x1,y0,y1,h in mc.BUILDINGS:
    ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor="#d5dce1",edgecolor=GREY,zorder=0))
ax.set(xlim=(0,55),ylim=(61,99),xlabel="East (m)",ylabel="North (m)",aspect="equal")
ax.legend(frameon=False,loc="upper left")
save(fig,"routes")
fig,ax=plt.subplots(figsize=(6.6,3.8))
colors={"T1":TEAL,"T2":BLUE,"T3":GOLD}
for idx,(veh,events) in enumerate(b["timelines"].items()):
    grouped=collections.defaultdict(dict)
    for e in events: grouped[e["target"]][e["event"]]=e["t"]
    for task,t in grouped.items():
        for p,q,alpha in (("depart","arrive",.25),("arrive","pointing_done",.45),
                          ("pointing_done","obs_start",.14),("obs_start","obs_end",1)):
            ax.barh(idx,t[q]-t[p],left=t[p],height=.48,color=colors[task],alpha=alpha)
        ax.text(t["obs_start"]+.15,idx,task,va="center",color="white",fontsize=8)
ax.set(yticks=range(5),yticklabels=list(b["timelines"]),xlabel="Absolute time (s)")
ax.invert_yaxis()
ax.axvline(5, color=GREY, lw=1, ls="--")
ax.grid(axis="x", alpha=.18)
save(fig,"timeline")
fig,ax=plt.subplots(figsize=(6.6,3.3))
x=np.linspace(0,100,121)
ax.plot(x,[prob_nonlinear_fast(v) for v in x],color=TEAL,lw=2)
q3=load("problem3_results_v2.json")
s=q3["nonlinear_boundary_smax_m"]
ax.axhline(.95,color=GREY,ls="--",lw=1)
ax.plot([s],[.95],"o",color=GOLD)
ax.annotate(f"{s:.3f} m", (s,.95), xytext=(-65,-25), textcoords="offset points",arrowprops={"arrowstyle":"-","color":GREY})
ax.set(xlabel="Travel distance (m)",ylabel="Probability within 5 degrees",xlim=(0,100),ylim=(.83,1.01))
ax.grid(axis="y",alpha=.18)
save(fig,"probability")
fig,ax=plt.subplots(figsize=(6.6,3.6))
limit=q3["constraint_at_80m"]["Bmax_sigma_p_m"]
a=np.linspace(0,limit,100)
ax.fill_between(a,0,(limit-a)/80,color=TEAL,alpha=.22)
ax.plot(a,(limit-a)/80,color=TEAL,lw=2)
ax.plot(.3,.02,"x",color=GOLD,ms=10,label="Original model")
ax.plot(.3,.005,"o",color=BLUE,label="Feasible example")
ax.set(xlim=(0,1.75),ylim=(0,.023),xlabel="Intercept a (m)",ylabel="Drift rate b (m/m)")
ax.legend(frameon=False)
save(fig,"feasible")
q4=load("problem4_official.json")
fig,ax=plt.subplots(figsize=(6.5,3.3))
labels=(("Rescheduling wins",TEAL,1),("Tie","#aebec9",0),("Enhanced retention wins",GOLD,-1))
for i,duration in enumerate((0,3,15,25)):
    rows=[r for r in q4["scenarios"] if outage_timing(r)[1]==duration]
    total=0
    for label,color,outcome in labels:
        count=sum(verdict(r)==outcome for r in rows)
        ax.bar(i,count,bottom=total,color=color,label=label if i==0 else None)
        total+=count
    ax.text(i,total+.3,str(total),ha="center")
ax.set(xticks=range(4),xticklabels=["0","3","15","25"],ylim=(0,23),
       xlabel="Actual outage duration (s)",ylabel="Design scenarios")
ax.legend(frameon=False,loc="upper right",fontsize=9)
save(fig,"outage")
