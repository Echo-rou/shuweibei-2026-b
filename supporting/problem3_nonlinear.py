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
"""以非线性方位角和二维 Gauss-Hermite 积分求 95% 边界。"""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import json, math
from scipy.optimize import brentq
from scipy.stats import norm
import numpy as np

SIGX0=0.3; SIGX1=0.02
SZ=0.8; SC=0.6
D=40.0
LIM=5.0; PREQ=0.95
Z=norm.ppf(0.975)
SQ2=math.sqrt(2.0)

def analytic_smax():
    B=D*math.sqrt(math.radians(LIM/Z)**2-math.radians(SZ)**2-math.radians(SC)**2)
    return (B-SIGX0)/SIGX1

@lru_cache(maxsize=8)
def gh_nodes(n):
    x,w=np.polynomial.hermite.hermgauss(n)
    return x*SQ2, w/math.sqrt(math.pi)


def prob_nonlinear_fast(s, sig_a=SIGX0, sig_b=SIGX1, nodes=80):
    """将独立零偏与控制误差合并为正态后，对位置误差做二维积分。"""
    X,W=gh_nodes(nodes)
    sp=sig_a+sig_b*s
    s_g=np.deg2rad(math.sqrt(SZ**2+SC**2))
    dx=sp*X[:,None]
    dy=sp*X[None,:]
    err=np.arctan2(-dy,D-dx)
    # 对零均值正态扰动g，E[1(|err+g|<=L)] = Phi((L-err)/sg)-Phi((-L-err)/sg)
    p=norm.cdf((math.radians(LIM)-err)/s_g)-norm.cdf((-math.radians(LIM)-err)/s_g)
    return float(np.sum(W[:,None]*W[None,:]*p))

def solve_boundary():
    f=lambda s: prob_nonlinear_fast(s)-PREQ
    return brentq(f,0,200,xtol=1e-8)

def main():
    s_lin=analytic_smax()
    s_nl=solve_boundary()
    res={
      "z_0.975":Z,
      "linear_first_order_smax_m":round(s_lin,6),
      "linear_first_order_prob_at_smax":round(prob_nonlinear_fast(s_lin),8),
      "nonlinear_boundary_smax_m":round(s_nl,6),
      "prob_at_boundary_low":round(prob_nonlinear_fast(s_nl-0.01),8),
      "prob_at_boundary_high":round(prob_nonlinear_fast(s_nl+0.01),8),
      "prob_at_80m_nonlinear":round(prob_nonlinear_fast(80.0),8),
      "constraint_at_80m":{},
      "unit_note":"all sigma_az and bearing limits are converted from degrees to radians before atan/normal CDF"
    }
    # 80m a,b 约束：数值求 B=max sigma_p at 80m under nonlinear model
    fB=lambda B: prob_nonlinear_fast(80.0, sig_a=B, sig_b=0.0)
    Bmax=brentq(lambda B:fB(B)-PREQ, 0.1, 10.0, xtol=1e-8)
    res["constraint_at_80m"]={
      "Bmax_sigma_p_m":round(Bmax,6),
      "feasible_region":"0 <= a <= Bmax, 0 <= b <= (Bmax-a)/80",
      "example_a":0.3,
      "example_b_max_given_a03":round((Bmax-0.3)/80,8),
      "example_prob_a03_bmax":round(prob_nonlinear_fast(80.0,0.3,(Bmax-0.3)/80),8),
      "example_prob_a03_b0005":round(prob_nonlinear_fast(80.0,0.3,0.005),8)
    }
    with open(Path(__file__).resolve().with_name("problem3_results_v2.json"),"w",encoding="utf-8") as fp:
        json.dump(res,fp,ensure_ascii=False,indent=2)
    print(json.dumps(res,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
