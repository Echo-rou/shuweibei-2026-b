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
"""Problem 3: gimbal 指向方位角偏差的误差传播、距离阈值与蒙特卡洛验证。

运行（Windows）：
  python -m pip install -r requirements_core.txt
  python -X utf8 problem3_v3.py

所有输出均写入脚本所在目录（当前工作区）。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

try:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
except Exception:
    plt = None

HERE = Path(__file__).resolve().parent

# 题目常量
D = 40.0
SIG0 = 0.3
K = 0.02
SIG_ZERO_DEG = 0.8
SIG_CTRL_DEG = 0.6
LIMIT_DEG = 5.0
TARGET_PROB = 0.95
Z95 = float(norm.ppf(0.5 + TARGET_PROB / 2.0))

SIG_ZERO_RAD = math.radians(SIG_ZERO_DEG)
SIG_CTRL_RAD = math.radians(SIG_CTRL_DEG)
LIMIT_RAD = math.radians(LIMIT_DEG)

N_MC = 200_000
SEED = 20251120
S_GRID = np.linspace(0.0, 120.0, 241)
PHI_GRID_DEG = np.linspace(-180.0, 180.0, 721)


def deg2(rad2: float) -> float:
    return math.degrees(math.sqrt(rad2)) ** 2


def loc_sigma(s: float | np.ndarray, a: float = SIG0, b: float = K) -> float | np.ndarray:
    return a + b * np.asarray(s)


def bearing_var_rad2(s: float | np.ndarray, kappa: float = 1.0,
                     a: float = SIG0, b: float = K) -> float:
    """Var(Delta psi) (rad^2); kappa 为定位误差方位投影系数。

    题设 δx,δy 独立同分布 ⇒ 各向同性，κ=1 且与相对方位 φ 无关。
    若只考虑单轴定位误差（或协方差各向异性），κ=sin^2(φ)∈[0,1]；
    最坏 κ=1，均匀方位平均 κ=1/2。
    """
    sigma_p = float(loc_sigma(s, a, b))
    return kappa * (sigma_p / D) ** 2 + SIG_ZERO_RAD ** 2 + SIG_CTRL_RAD ** 2


def bearing_sigma_deg(s: float | np.ndarray, kappa: float = 1.0,
                      a: float = SIG0, b: float = K) -> float:
    return math.degrees(math.sqrt(bearing_var_rad2(s, kappa, a, b)))


def exact_prob_deg(s: float | np.ndarray, kappa: float = 1.0,
                   a: float = SIG0, b: float = K) -> float:
    sd = bearing_sigma_deg(s, kappa, a, b)
    return float(2.0 * norm.cdf(LIMIT_DEG / sd) - 1.0)


def solve_s_max(kappa: float = 1.0, a: float = SIG0, b: float = K) -> float:
    budget = (LIMIT_RAD / Z95) ** 2 - SIG_ZERO_RAD ** 2 - SIG_CTRL_RAD ** 2
    sigma_p_max = D * math.sqrt(budget / kappa)
    return (sigma_p_max - a) / b


def brentq_s_max(kappa: float = 1.0) -> float:
    f = lambda s: exact_prob_deg(s, kappa) - TARGET_PROB
    return float(brentq(f, 0.0, 20000.0, xtol=1e-10, rtol=1e-14))


def localization_bearing_error(x, y, phi):
    """Position error is estimated minus true, projected onto radial/left axes."""
    cos_phi, sin_phi = math.cos(phi), math.sin(phi)
    radial = x * cos_phi + y * sin_phi
    transverse_left = -x * sin_phi + y * cos_phi
    return np.arctan2(-transverse_left, D - radial)


def verify_bearing_direction():
    """Check directed errors against the geometry in global coordinates."""
    cases = ((0.0, 0.0, 1.0, -1), (90.0, 1.0, 0.0, 1), (90.0, -1.0, 0.0, -1))
    checks = []
    for phi_deg, x, y, sign in cases:
        phi = math.radians(phi_deg)
        global_bearing = math.atan2(D * math.sin(phi) - y, D * math.cos(phi) - x)
        expected = (global_bearing - phi + math.pi) % (2 * math.pi) - math.pi
        actual = float(localization_bearing_error(x, y, phi))
        assert sign * actual > 0 and math.isclose(actual, expected, abs_tol=1e-14)
        checks.append(dict(phi_deg=phi_deg, dx_m=x, dy_m=y, error_deg=math.degrees(actual)))
    return checks


def mc_prob(s: float, phi_deg: float, kappa_mode: str = "isotropic",
            n: int = N_MC, seed: int = SEED) -> dict:
    """直接仿真 wrap(atan2 定位项 + 零偏 + 控制项)。

    isotropic: δx,δy 均参与（题设）。
    single_axis: 仅 δx 参与，用于 κ=sin^2(phi) 的单轴敏感性分析。
    """
    rng = np.random.default_rng(seed)
    sigma_p = float(loc_sigma(s))
    eps = rng.normal(0.0, sigma_p, size=(n, 2))
    zero = rng.normal(0.0, SIG_ZERO_RAD, size=n)
    ctrl = rng.normal(0.0, SIG_CTRL_RAD, size=n)
    phi = math.radians(phi_deg)
    if kappa_mode not in ("isotropic", "single_axis"):
        raise ValueError(f"Unknown Monte Carlo mode: {kappa_mode}")
    y = 0.0 if kappa_mode == "single_axis" else eps[:, 1]
    az = localization_bearing_error(eps[:, 0], y, phi)
    delta = (az + zero + ctrl + math.pi) % (2 * math.pi) - math.pi
    p = float((np.abs(delta) <= LIMIT_RAD).mean())
    return {
        "case": kappa_mode, "s": s, "phi_deg": phi_deg, "n": n, "prob": p,
        "mc_se": math.sqrt(p * (1.0 - p) / n),
        "delta_mean_deg": math.degrees(float(np.mean(delta))),
        "delta_sd_deg": math.degrees(float(np.std(delta))),
    }


def mc_variance_check(s: float, n: int = N_MC, seed: int = SEED + 1) -> dict:
    rng = np.random.default_rng(seed)
    sigma_p = float(loc_sigma(s))
    y = rng.normal(0.0, sigma_p, n)
    x = rng.normal(0.0, sigma_p, n)
    loc = localization_bearing_error(x, y, 0.0)
    zero = rng.normal(0.0, SIG_ZERO_RAD, n)
    ctrl = rng.normal(0.0, SIG_CTRL_RAD, n)
    v = np.var(loc + zero + ctrl)
    theory = (sigma_p / D) ** 2 + SIG_ZERO_RAD ** 2 + SIG_CTRL_RAD ** 2
    return {
        "s": s, "n": n,
        "var_total_mc_deg2": deg2(v),
        "var_total_theory_deg2": deg2(theory),
        "relative_error": abs(deg2(v) / deg2(theory) - 1.0),
    }


def write_plot(results: dict, path: Path) -> None:
    if plt is None:
        return
    s_vals = S_GRID
    sd_iso = np.array([bearing_sigma_deg(float(s), 1.0) for s in s_vals])
    p_iso = np.array([exact_prob_deg(float(s), 1.0) for s in s_vals])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(s_vals, sd_iso, lw=2, color="#1f77b4")
    axes[0].axhline(LIMIT_DEG / Z95, ls="--", color="red", label="5deg/1.96")
    axes[0].set_xlabel("累计行驶距离 s (m)")
    axes[0].set_ylabel("sigma_DeltaPsi (deg)")
    axes[0].set_title("一阶方位角标准差（题设各向同性）")
    axes[0].legend()
    axes[1].plot(s_vals, p_iso, lw=2, color="#2ca02c")
    axes[1].axhline(TARGET_PROB, ls="--", color="red", label="0.95")
    axes[1].set_ylim(0.0, 1.01)
    axes[1].set_xlabel("累计行驶距离 s (m)")
    axes[1].set_ylabel("P(|DeltaPsi|<=5deg)")
    axes[1].set_title("一阶达标概率（题设各向同性）")
    axes[1].legend()
    contrib = results["variance_contributions_deg2_at_s80"]
    labels = list(contrib.keys())
    values = [contrib[k] for k in labels]
    axes[2].bar(labels, values, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    axes[2].set_ylabel("方差贡献 (deg^2)")
    axes[2].set_title("80 m 处一阶方差贡献")
    for i, v in enumerate(values):
        axes[2].text(i, v, f"{v:.4f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def f6(x: float) -> str:
    return f"{x:.6f}"


def build_report(res: dict, path: Path) -> None:
    p = res["parameters"]
    iso = res["isotropic_case"]
    aniso = res["single_axis_sensitivity"]
    cons = res["constraint_at_s80"]
    contrib = res["variance_contributions_deg2_at_s80"]
    total = sum(contrib.values())
    mc = res["monte_carlo"]
    mcvar = res["mc_variance_check_at_s80"]
    nonlinear = res["nonlinear_probability_reference"]
    boundary = mc["rows"][-2]
    se_gap = (boundary["prob"] - nonlinear["linear_first_order_prob_at_smax"]) / boundary["mc_se"]

    rows = "\n".join(
        f"| {r['case']} | {r['s']:.2f} | {r['phi_deg']} | {r['n']} | "
        f"{r['prob']:.6f} | {r['analytical_prob']:.6f} | {r['mc_se']:.6f} | "
        f"{r['delta_mean_deg']:.4f} | {r['delta_sd_deg']:.4f} |"
        for r in mc["rows"]
    )

    report = f"""# Problem 3 求解报告：定位与指向误差对方位角精度的影响

正式非线性积分的 95% 行驶距离为 {nonlinear['nonlinear_boundary_smax_m']:.6f} m。
一阶模型给出的边界距离为 {nonlinear['linear_first_order_smax_m']:.6f} m，同点的非线性积分概率为 {nonlinear['linear_first_order_prob_at_smax']:.8f}，20 万次直接抽样频率为 {boundary['prob']:.6f}，抽样标准误为 {boundary['mc_se']:.8f}，相差约 {abs(se_gap):.2f} 个抽样标准误。后文标出作为近似对照的一阶解析量。
样本定位误差定义为估计位置减真实位置。两种抽样均将其投影至同一个左向横轴，再取其相反数形成目标相对估计位置的横坐标。

## 1. 误差传播模型

取车辆真实位置 P 为原点，目标 T=(D cos φ, D sin φ)，D={f6(p['D_m'])} m。
估计位置 P'=P+(δx,δy)，δx,δy 独立同分布 N(0,σ_p²)，σ_p(s)=0.3+0.02s。

gimbal 按 P' 计算指向：ψ_cmd=atan2(D sinφ−δy, D cosφ−δx)+b_z+b_c，
真值 ψ_true=φ；b_z~N(0,(0.8°)²)、b_c~N(0,(0.6°)²)，相互独立。
Δψ=wrap_[-180°,180°)(ψ_cmd−ψ_true)。

一阶展开（σ_p/D≪1）：令 e_φ=(−sinφ, cosφ) 为横向单位向量，则

ε_loc = (sinφ·δx − cosφ·δy)/D，

Var(ε_loc|φ) = (σ_x² sin²φ + σ_y² cos²φ)/D²。

**题设 σ_x=σ_y=σ_p（各向同性）时，sin²φ+cos²φ=1，故**

Var(ε_loc) = σ_p²/D²，与相对方位 φ 无关。

Var(Δψ|φ) = σ_p²/D² + σ_z² + σ_c²  (rad²)，Δψ≈N(0,Var)。
wrap 在标准差为度级时对 |Δψ|≤5° 的概率无实质影响。

### 关于“相对方位”的说明（ worst / average ）

若定位误差协方差各向异性，或只考虑单轴误差，则可写
Var(ε_loc|φ)=κ·σ_p²/D²，κ=sin²φ∈[0,1]（取 δx 为敏感轴）：

- 最坏方位 κ=1：φ=±90°，横向投影最大，Var=σ_p²/D²+σ_z²+σ_c²；
- 均匀方位平均 κ=E[sin²φ]=1/2，Var=σ_p²/(2D²)+σ_z²+σ_c²。

**可操作选择**：题目给定 δx,δy 同方差，故严格模型下 κ≡1，worst=average；
保守部署直接采用 κ=1。若实际系统中仅有单轴误差显著，则 κ=1 仍为保守上界，
κ=1/2 可作为平均情形参考（本结果同时给出）。

## 2. 达标概率与最大累计行驶距离

P(|Δψ|≤5°)=2Φ(5°/σ_Δψ)−1≥0.95 ⇔ σ_Δψ≤5°/z_0.975={f6(p['sd_limit_deg'])}°，
即 Var≤{f6(p['var_limit_deg2'])}°²（{f6(p['var_limit_rad2'])} rad²）。

固定 gimbal 方差 = {f6(p['fixed_var_deg2'])}°²（标准差 1.0°），小于上限。

题设各向同性（κ=1，亦为最坏方位）：

- 允许定位标准差 σ_p≤D·√({f6(p['var_limit_rad2'])}−σ_z²−σ_c²)={f6(iso['sigma_p_max'])} m；
- s_max=({f6(iso['sigma_p_max'])}−0.3)/0.02={f6(iso['s_max_analytic_m'])} m；
- s=80 m 时 σ_p=1.9 m，σ_Δψ={f6(iso['sd_at_80_deg'])}°，P={f6(iso['prob_at_80'])}<0.95。

Brent 数值解 P(s)−0.95=0 得 s={f6(iso['s_max_brentq_m'])} m，与解析一致；
代回正态 CDF 得 P={f6(iso['prob_at_smax'])}。

单轴平均情形（κ=1/2）：σ_p 上限 {f6(aniso['sigma_p_max'])} m，
s_max={f6(aniso['s_max_analytic_m'])} m，s=80 m 概率 {f6(aniso['prob_at_80'])}。

**结论**：按题设与保守准则，最大累计行驶距离 s_max ≈ {f6(iso['s_max_analytic_m'])} m。
若确认单轴误差模型且按平均方位，则可放宽到约 {f6(aniso['s_max_analytic_m'])} m。

## 3. s=80 m 仍达标时 a,b 的约束（σ_p=a+bs，a,b≥0）

κ=1（题设/最坏）条件：(a+80b)/D ≤ √({f6(p['var_limit_rad2'])}−σ_z²−σ_c²)。
根号内={f6(cons['radicand'])} rad²>0，定位预算 B={f6(cons['budget_m'])} m。
可行域：0≤a≤B，0≤b≤(B−a)/80（第一象限三角形）；b 全局上界 {f6(cons['b_max_global'])}。
典型可行组合 a=0.3,b=0.005：σ_p(80)=0.7 m≤B，P={f6(cons['typical_pair']['prob'])}≥0.95。

κ=1/2（单轴平均）时预算 B_avg={f6(aniso['budget_m'])} m，
可行域 0≤a≤B_avg，0≤b≤(B_avg−a)/80，b 上界 {f6(aniso['b_max_global'])}。

## 4. 三类误差源的相对贡献（s=80 m，κ=1）

| 误差源 | 方差贡献 (deg²) | 占比 |
|---|---:|---:|
| 定位误差 | {f6(contrib['localization_deg2'])} | {100*contrib['localization_deg2']/total:.4f}% |
| gimbal 零偏 | {f6(contrib['gimbal_zero_deg2'])} | {100*contrib['gimbal_zero_deg2']/total:.4f}% |
| gimbal 控制 | {f6(contrib['gimbal_control_deg2'])} | {100*contrib['gimbal_control_deg2']/total:.4f}% |
| 合计 | {f6(total)} | 100% |

定位误差占约 {100*contrib['localization_deg2']/total:.2f}%，
零偏+控制约占 {100*(contrib['gimbal_zero_deg2']+contrib['gimbal_control_deg2'])/total:.2f}%。

**部署建议**：在 D=40 m 且里程累积到 80 m 时，定位误差是主导项；
应优先抑制 b（里程漂移，如 IMU/轮速融合、里程计标定、定期重定位）。
若仅靠 gimbal 校准，固定误差合计仅 1.0°，远小于定位项 2.72°（标准差）。
若需满足 5°@95%，把 b 从 0.02 降到 ≤{f6(cons['b_max_with_a03'])}（保持 a=0.3）即可。

## 5. 近似适用性与蒙特卡洛验证

s=80 m 时 σ_p/D=1.9/40=0.0475≪1，一阶展开成立；Δψ 标准差约 3°，wrap 无实质影响。
蒙特卡洛每格 n={p['mc_n']}，直接 atan2+wrap，未使用一阶公式：

| 情形 | s(m) | phi(deg) | 样本数 | MC概率 | 解析概率 | MC标准误 | 均值(deg) | 标准差(deg) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

{rows}

方差分解（s=80 m，n={p['mc_n']}）：MC={f6(mcvar['var_total_mc_deg2'])} deg²，
理论={f6(mcvar['var_total_theory_deg2'])} deg²，相对偏差 {mcvar['relative_error']:.4%}。

相对方位验证：φ 网格上各向同性定位方差恒为 {f6(res['phi_dependence']['isotropic_deg2'])} deg²；
单轴投影方差最大 {f6(res['phi_dependence']['single_axis_max_deg2'])} deg²（φ=±90°），
均值 {f6(res['phi_dependence']['single_axis_mean_deg2'])} deg²，与理论 1/2 系数一致。

## 6. 可复现产物

- 代码：problem3_v3.py
- 结果：problem3_results_v3.json
- 图表：p3_error_contrib_v3.png
- 报告：problem3_report_v3.md
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    directions = verify_bearing_direction()
    sd_limit_rad = LIMIT_RAD / Z95
    sd_limit_deg = math.degrees(sd_limit_rad)
    fixed_var_rad2 = SIG_ZERO_RAD ** 2 + SIG_CTRL_RAD ** 2
    var_budget_rad2 = sd_limit_rad ** 2 - fixed_var_rad2
    budget_m = D * math.sqrt(var_budget_rad2)

    s_iso = solve_s_max(1.0)
    s_aniso = solve_s_max(0.5)
    s_iso_num = brentq_s_max(1.0)
    s_aniso_num = brentq_s_max(0.5)

    sigma_p80 = float(loc_sigma(80.0))
    contrib = {
        "localization_deg2": deg2((sigma_p80 / D) ** 2),
        "gimbal_zero_deg2": deg2(SIG_ZERO_RAD ** 2),
        "gimbal_control_deg2": deg2(SIG_CTRL_RAD ** 2),
    }

    iso_var = np.full_like(PHI_GRID_DEG, deg2((sigma_p80 / D) ** 2))
    single_var = np.degrees(np.sqrt((sigma_p80 / D) ** 2 * np.sin(np.deg2rad(PHI_GRID_DEG)) ** 2)) ** 2
    phi_dependence = {
        "isotropic_deg2": float(iso_var.mean()),
        "single_axis_max_deg2": float(single_var.max()),
        "single_axis_mean_deg2": float(single_var.mean()),
        "single_axis_argmax_deg": float(PHI_GRID_DEG[int(np.argmax(single_var))]),
    }

    # MC：各向同性（κ=1）在多个 s；单轴平均（κ=1/2）用随机 φ 与仅 δx。
    mc_rows = []
    for s in (0.0, 40.0, 80.0, s_iso):
        r = mc_prob(s, 90.0, "isotropic")
        r["analytical_prob"] = exact_prob_deg(s, 1.0)
        mc_rows.append(r)

    # A 45-degree fixed bearing has the same linear variance coefficient as the
    # orientation-averaged coefficient. Report this as a fixed-bearing trial.
    single = mc_prob(80.0, 45.0, "single_axis")
    single["analytical_prob"] = exact_prob_deg(80.0, 0.5)
    mc_rows.append(single)
    mcvar = mc_variance_check(80.0)

    a_pair, b_pair = 0.3, 0.005
    pair_sigma = a_pair + 80.0 * b_pair
    from problem3_nonlinear import prob_nonlinear_fast, solve_boundary

    nonlinear_reference = json.loads((HERE / "problem3_results_v2.json").read_bytes())
    assert math.isclose(solve_boundary(), nonlinear_reference["nonlinear_boundary_smax_m"], abs_tol=6e-7)
    probability = prob_nonlinear_fast(s_iso)
    assert abs(probability - nonlinear_reference["linear_first_order_prob_at_smax"]) < 1e-8
    mc_boundary = mc_rows[-2]
    assert abs(probability - mc_boundary["prob"]) < 4 * mc_boundary["mc_se"]
    results = {
        "nonlinear_probability_reference": nonlinear_reference,
        "direction_checks": directions,
        "parameters": {
            "D_m": D,
            "sigma_p_model_original": {"a": SIG0, "b": K},
            "sigma_zero_deg": SIG_ZERO_DEG,
            "sigma_control_deg": SIG_CTRL_DEG,
            "limit_deg": LIMIT_DEG,
            "target_prob": TARGET_PROB,
            "z_0_975": Z95,
            "sd_limit_deg": sd_limit_deg,
            "sd_limit_rad": sd_limit_rad,
            "var_limit_deg2": sd_limit_deg ** 2,
            "var_limit_rad2": sd_limit_rad ** 2,
            "fixed_var_deg2": deg2(fixed_var_rad2),
            "fixed_sd_deg": math.degrees(math.sqrt(fixed_var_rad2)),
            "mc_n": N_MC,
            "mc_seed": SEED,
        },
        "isotropic_case": {
            "definition": "sigma_x=sigma_y=sigma_p (题目给定); also conservative kappa=1",
            "s_max_analytic_m": s_iso,
            "s_max_brentq_m": s_iso_num,
            "sigma_p_max": budget_m,
            "prob_at_smax": exact_prob_deg(s_iso, 1.0),
            "sd_at_80_deg": bearing_sigma_deg(80.0, 1.0),
            "prob_at_80": exact_prob_deg(80.0, 1.0),
        },
        "single_axis_sensitivity": {
            "definition": "kappa=sin^2(phi); worst kappa=1, uniform mean kappa=0.5",
            "s_max_analytic_m": s_aniso,
            "s_max_brentq_m": s_aniso_num,
            "sigma_p_max": D * math.sqrt(var_budget_rad2 / 0.5),
            "budget_m": D * math.sqrt(var_budget_rad2 / 0.5),
            "b_max_global": D * math.sqrt(var_budget_rad2 / 0.5) / 80.0,
            "prob_at_80": exact_prob_deg(80.0, 0.5),
        },
        "phi_dependence": phi_dependence,
        "constraint_at_s80": {
            "radicand": var_budget_rad2,
            "budget_m": budget_m,
            "b_max_global": budget_m / 80.0,
            "b_max_with_a03": (budget_m - 0.3) / 80.0,
            "feasible_region": "0 <= a <= B, 0 <= b <= (B-a)/80",
            "typical_pair": {
                "a": a_pair, "b": b_pair, "sigma_p_at_80": pair_sigma,
                "prob": exact_prob_deg(80.0, 1.0, a_pair, b_pair),
                "feasible": bool(pair_sigma <= budget_m),
            },
        },
        "variance_contributions_deg2_at_s80": contrib,
        "monte_carlo": {"rows": mc_rows},
        "mc_variance_check_at_s80": mcvar,
        "operational_insight": {
            "dominant_error": "localization error at s=80m under given isotropic model",
            "recommendation": "reduce odometry/IMU drift b first; gimbal fixed errors are secondary",
        },
    }

    out_json = HERE / "problem3_results_v3.json"
    out_md = HERE / "problem3_report_v3.md"
    out_png = HERE / "p3_error_contrib_v3.png"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    build_report(results, out_md)
    write_plot(results, out_png)

    print("=== Problem 3 summary ===")
    print(f"z0.975={Z95:.8f}, 5deg/z={sd_limit_deg:.6f} deg")
    print(f"gimbal fixed sd={math.degrees(math.sqrt(fixed_var_rad2)):.6f} deg")
    print(f"isotropic/worst s_max={s_iso:.6f} m (brentq {s_iso_num:.6f})")
    print(f"single-axis average s_max={s_aniso:.6f} m (brentq {s_aniso_num:.6f})")
    print(f"P80 isotropic={exact_prob_deg(80.0,1.0):.8f}, single_avg={exact_prob_deg(80.0,0.5):.8f}")
    print(f"contrib deg2 at s80: {contrib}")
    print(f"MC at s_max: {mc_rows[-2]['prob']:.6f} vs analytic {mc_rows[-2]['analytical_prob']:.6f}")
    print(f"outputs: {out_json.name}, {out_md.name}, {out_png.name if out_png.exists() else '(no plot)'}")


if __name__ == "__main__":
    main()
