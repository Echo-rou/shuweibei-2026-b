# 2026 数维杯秋季赛 B 题 · 协同移动观测车无人机定位

2026 年第十二届数维杯全国大学生数学建模挑战赛（秋季赛）B 题《Rapid UAV Localization via Coordinated Mobile Vehicles》的参赛作品归档。三人团队完成，本仓库公开最终提交的论文、支撑材料与关键图表，供复现与交流。

- 最终论文（英文，26 页，含 AI 使用记录附录）：[`paper-SWBMCM2630751.pdf`](paper-SWBMCM2630751.pdf)
- 支撑材料原始压缩包（论文、代码、结果、场景附录）：[`supporting-materials-SWBMCM2630751.zip`](supporting-materials-SWBMCM2630751.zip)
- 支撑材料解压后的可浏览版本：[`supporting/`](supporting/)
- 关键图表：[`figures/`](figures/)

> 论文与支撑材料按官网最终上传件原样保存；支撑材料在仓库中同时提供未改动的 ZIP 和解压目录。本仓库不包含承诺书、签名、队员个人信息、报名账号或个人电脑路径。

## 问题与方法

场景是一个 100 m × 100 m 的场地，建筑遮挡视线，5 辆移动观测车用方位角（bearing-only）观测 3 个 UAV 告警点。题目分为四问：

1. **单站可观测性与最优站位**：建筑视线遮挡下，枚举可观测站点；以圆形车体净空（而非矩形外扩）判定，最大化水平距离倒数并按到调度中心的距离打破平局。
2. **双车站位与多告警调度**：两站方位交会定位精度下界；5 辆车服务 3 个告警的调度，比较 2.5 m 网格全搜索、最近分配基线与连续局部优化。
3. **指向误差与定位指标**：把位置误差与云台指向误差传播到水平指向角，计算 95% 概率保持 ±5° 所需的最大里程和 80 m 处的定位标准差要求。
4. **扰动与恢复**：在新告警、车辆失效与通信中断下，比较“完整重调度”与“增强保留”策略，覆盖 62 个设计场景、3 个核验场景与 120 个随机场景。

## 最终提交中的主要结果

以下数值来自最终提交论文（摘要与正文），均为该次竞赛提交时的记录，本仓库未重新运行求解：

| 问题 | 结果 |
|---|---|
| 问题 1 | 0.25 m 网格上圆形净空可观测站 90,437 个（矩形外扩为 90,412 个，多 25 个）；最优站 (80.5000, 63.6487) m，观测质量 0.1319 m⁻¹ |
| 问题 2（精度） | 最小允许距离下的正交站对达到 T2 精度下界 0.1016 m；10 组车对中 3 组在 30 s 内达到该下界 |
| 问题 2（调度） | 2.5 m 网格冻结排程把最晚启动从最近分配的 26.2500 s 降到 10.8351 s；连续局部优化得到 10.5146 s，再降 0.3206 s（2.9585%） |
| 问题 3 | 95% 概率保持 ±5° 的最大里程 66.8373 m；80 m 处概率 0.9151，所需定位标准差不超过 1.6367 m |
| 问题 4 | 62 个设计场景：49 胜、11 负、2 平；120 个随机场景胜率 82.50%（95% Wilson CI 74.72%–88.26%） |

更细的验证证据见论文第 27 节与支撑材料中的验收记录：Q1 圆形净空与视线独立测试复现 90,412 / 90,437；Q2(2) 全网格证书上下界区间宽约 4×10⁻⁹ s；Q4 覆盖 62 个设计场景与 3 个核验场景、975 条逐车时间线。

## 目录结构

```text
shuweibei-2026-b/
├── README.md
├── paper-SWBMCM2630751.pdf                 # 最终提交论文（英文，26 页）
├── supporting-materials-SWBMCM2630751.zip  # 官网提交的支撑材料原包
├── supporting/                             # 支撑包解压内容（可浏览）
│   ├── README.md                           # 原始支撑材料说明
│   ├── english_manuscript_source_v4.md     # 论文英文源稿
│   ├── model_common.py                     # 公共几何与视线模型
│   ├── problem1.py / problem2_1_solution.py / problem2_2_v2b.py
│   ├── problem3_v3.py / problem3_nonlinear.py / problem4.py
│   ├── q22_optimality.py / verify_q1_circle.py / run_official_q4.py
│   ├── frozen_baseline_full_grid.json      # 2.5 m 冻结基线
│   ├── historical/                         # 早期 36 s 基线（历史对比用）
│   ├── problem*_results.json / problem4_official.json
│   ├── reference_results/                  # 扩展分析参考结果
│   ├── paper_figures/                      # 论文图
│   └── B_English_Scenario_Appendix.pdf     # 65 个官方与核验场景附录
└── figures/                                # 从论文图中提取的关键图
```

## 复现

依赖版本来自支撑包内的 `requirements_core.txt` / `requirements_extended.txt` 与原始 README：Python 3.13.7、NumPy 2.3.5、SciPy 1.18.1、Matplotlib 3.10.9。其余仅用标准库。建议在独立虚拟环境中解压支撑包后运行：

```powershell
python -m pip install -r supporting/requirements_core.txt
cd supporting

# 校验冻结基线与已保存时间线
python -X utf8 validate_release.py

# 重算主模型（会覆盖脚本旁的结果文件，请用新解压副本）
python -X utf8 problem1.py
python -X utf8 verify_q1_circle.py
python -X utf8 problem2_1_solution.py
python -X utf8 verify_nearest_assignment.py
python -X utf8 q22_optimality.py
python -X utf8 problem3_v3.py
python -X utf8 problem3_nonlinear.py
python -X utf8 run_official_q4.py

# 扩展分析（数分钟）
python -m pip install -r requirements_extended.txt
python -X utf8 run_extended_analyses.py
python -X utf8 verify_extended_results.py
```

`run_extended_analyses.py` 把复现结果与 Figure 22 写入 `reproduced/`，不改动冻结的参考结果。注意：`validate_release.py` 和 `run_extended_analyses.py` 应各自在全新解压目录中运行，因为主模型重算会写回脚本旁的结果文件。预期成功标志是脚本退出码 0、无哈希不一致错误，且 `verify_extended_results.py` 报告通过。

## 验证记录与边界

- 论文第 27 节“Model Verification and Reproduction”列出分问验证方式与结果；支撑包中的 `manifest.json` 记录文件哈希，`frozen_baseline_full_grid.json` 的 SHA-256 为 `CFF9212232F304F3E179DB392D51615185FE35186F1906C86B4446DC64A86F06`。
- 原始支撑包 README 说明：120 个随机场景对比为 99 胜、4 负、17 平；连续标称优化得到 10.514559 s；30 个场景的恢复基准平均在线最晚启动 33.833 s、平均连续下界 20.409 s，平均差 13.424 s。这些是扩展分析结果，与最终提交论文中的部分数字口径不同，引用时请注明来源。
- 早期 36 s 基线保留在 `historical/frozen_baseline_36s.json`，只用于历史对比；论文主结果使用 2.5 m 全网格冻结基线（10.835120 s）。不要把历史基线当成当前结果。
- 本仓库只做作品归档，不是完整的竞赛平台或在线服务；没有提供训练好的模型、Web 界面或持续维护承诺。
- 结果依赖题面给定的参数、几何与模型假设；网格搜索只证明离散网格上的最优性，连续优化结果为局部可行解。赛果（获奖等级）未在仓库中声明。
- 论文附录 A 与代码文件头记录了竞赛期间使用 OpenAI Codex 的范围（数据交叉核对、结果整理、连续优化/随机抽样/下界推导的代码实现与撰写、图表与排版）；建模与求解过程及人工复核记录见论文与支撑材料，引用时请保留这一说明。

## 原始材料说明

- 本仓库由最终提交件整理而来：`paper-SWBMCM2630751.pdf` 对应官网提交论文（SHA-256 `dc6a000a65e73cf16bf19568580f4ac32315eca0c010e7c0aa7cb5c0dfa67b15`），`supporting-materials-SWBMCM2630751.zip` 对应官网提交的支撑材料（SHA-256 `b70ee3f73074d22a9c0cfe9fe4c5ddf912f021dc89f07c9fc58ed8830ad96f6e`）。
- 支撑材料解压目录与 ZIP 内容一致，仅用于免解压浏览；以 ZIP 为准。
- 支撑包内文件与最终提交件同源；论文与支撑包中保留队号 `SWBMCM2630751`，这是竞赛提交件的一部分，不含个人姓名、签名或联系方式。
