# Problem B Supporting Materials

This archive accompanies the updated English manuscript for team BSWBMCM2630751. It preserves the official scenario appendix, the frozen 2.5 m schedule, and the original audited results. The frozen baseline reaches 10.835120 s. Its SHA-256 is CFF9212232F304F3E179DB392D51615185FE35186F1906C86B4446DC64A86F06.

## Reproduce the added analyses

Install the dependencies, extract the complete archive, and run the following commands from the extracted directory. The added analyses were tested with Python 3.13.7, NumPy 2.3.5, and Matplotlib 3.10.9.

~~~powershell
python -m pip install -r requirements_extended.txt
python -X utf8 run_extended_analyses.py
~~~

The full run takes several minutes. Results and Figure 22 are written to `reproduced/`. The reference results and the frozen official files stay intact. Run `python -X utf8 verify_extended_results.py` to check an existing reproduction.

| Manuscript sections | Calculation | Main output |
|---|---|---|
| 12 and 14 | Grid refinement and feasible witness replay | continuous_grid_study.json |
| 12 | Continuous pattern search and multi-start replay | continuous_refined.json, continuous_verified.json |
| 12 | Five tested reuse structures | continuous_multi_structure.json |
| 14 | Frozen-schedule sensitivity | sensitivity_true.json |
| 25 | 120 random scenarios (seed 20261124) and 30 pilot cases (seed 20261123) | q4_random_sampling.json, q4_random_30_20261123.json |
| 26 | Restricted-search diagnostic, 30 cases (seed 20261123) | q4_restricted_gap.json |
| 26 | Continuous recovery-state travel-budget bound and Figure 22 | q4_certified_lower_bound.json, figure_22.png |

The 120-scenario rescheduling comparison against enhanced retention is 99 wins, 4 losses, and 17 ties. The continuous nominal refinement yields 10.514559 s. For the separate 30-case recovery benchmark, the mean online latest start is 33.833 s and the mean continuous lower bound is 20.409 s. Their mean gap, 13.424 s, bounds the possible average improvement for schedules starting all required alerts under the modeled recovery rules. The earlier 11.094 s gap is kept as a restricted-search diagnostic.

For each pending alert and vehicle pair, the continuous bound retains the recorded positions and availability times of surviving vehicles. With speed v, availability times a1 and a2, individual required distances d1 and d2, and combined minimum travel D, the relaxed start is at least max(a1+d1/v, a2+d2/v, (a1+a2+D/v)/2). The individual distances follow from the minimum elevation-limited range. The combined distance is the greater of d1+d2 and the required station separation minus the pair's initial separation. Taking the minimum over pairs and then the maximum over pending alerts and preserved starts gives the scenario bound.

## Original model and appendix

The English scenario appendix follows the 65 official and verification cases in problem4_official.json. The original manifest and validation scripts remain available.

~~~powershell
python -X utf8 validate_release.py
~~~

The v4 source, builders, and historical schedule are included for provenance. The current manuscript is provided as a separate PDF and Word file.

## Recompute the main-model results

On Windows, run these commands from a fresh extraction. `validate_release.py` verifies
locked inputs and re-scores saved event timelines. The later commands recompute the main
results. They write output alongside the scripts, so keep another fresh extraction for
manifest verification or for the full extended run.

~~~powershell
python -m pip install -r requirements_core.txt
python -X utf8 validate_release.py
python -X utf8 problem1.py
python -X utf8 verify_q1_circle.py
python -X utf8 problem2_1_solution.py
python -X utf8 verify_nearest_assignment.py
python -X utf8 q22_optimality.py
python -X utf8 problem3_v3.py
python -X utf8 problem3_nonlinear.py
python -X utf8 run_official_q4.py
~~~

`problem3_nonlinear.py` calculates the nonlinear range and 80 m specification reported
in the Summary. `problem3_v3.py` covers the linear estimate and Monte Carlo checks.

## AI assistance notes

The Python file headers identify the tool and the affected work, with the manuscript's
reference [2] and Appendix A as the basis for the usage record. The headers distinguish the recorded usage dates from the public model release
(2026-11-17). OpenAI announcement: https://community.openai.com/t/gpt-6-2-astra-and-sol-are-now-available/1417531/
