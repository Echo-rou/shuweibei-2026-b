# 1. Problem and Site
The objective is to turn bearing measurements from mobile cameras into usable estimates of horizontal UAV positions. A single bearing constrains the target to a line. Two bearings locate it locally when their directions are sufficiently separated. Buildings constrain where stations can observe and the routes that vehicles can take to reach those stations.
The four tasks move from stationary feasibility to joint operations. We first locate a best observation station for T1. Next we place two stations for T2 and schedule five vehicles across three alerts. We then propagate position and gimbal error into the pointing direction. Finally we compare retention and reassignment when disturbances alter the schedule [1].
@figure site|Figure 1. Building footprints, initial vehicle positions and alert ground projections.
The site measures 100 m by 100 m. The horizontal axes point east and north. The dispatch center is O = (50, 50) m. We assume that all nominal positions in the scheduling problem are known at the level provided by the alert.
# 2. Inputs and Coordinates
Coordinates of the target projection follow directly from its alert azimuth θ and horizontal range R. Azimuth increases counterclockwise from east. The altitude H is measured from the same ground datum as the building heights.
@eq p = O + R(cos θ, sin θ).
@table alerts
@table vehicles
The camera is 2 m above ground. Each vehicle has radius 1.5 m and moves at 3 m/s. The gimbal drives the two axes simultaneously at 30°/s. Its allowable elevation interval is −10° to 80°.
The recorded building dimensions enter two different tests. The vehicle test is planar and uses clearance from the footprint. The observation test uses the entire building volume. Camera height therefore matters in visibility calculations even when horizontal routes are unaffected.
# 3. Circular Clearance and Sightlines
For a building rectangle [x₀,x₁] × [y₀,y₁], clamp the station coordinates to its two intervals. The difference on each axis gives the closest horizontal displacement to the original rectangle.
@eq dₓ = max(x₀ − x, 0, x − x₁),   dᵧ = max(y₀ − y, 0, y − y₁).
@eq Clearance = √(dₓ² + dᵧ²).
A station center must lie at least 1.5 m from each original rectangle. Equality is feasible for the disk. Both center coordinates must lie between 1.5 and 98.5 m. Straight offsets along building edges meet circular arcs about the corners. The square offsets used for the frozen route model provide a conservative alternative.
To test a sightline, write the camera-to-target segment using a parameter t in [0,1]. Each building bound gives an interval of valid t on one axis. A building blocks the view if the x, y and z intervals intersect within the segment. Sightline contact with the building counts as occlusion.
@table visibility
Elevation uses atan2(H − 2, r) with horizontal range r. A valid station passes the disk, angle and sightline tests together.
# 4. Observable Region for T1
The same 0.25 m grid was evaluated under the square-offset and circular-clearance conventions. The rounded geometry accepts 25 additional stations near corners that meet all observation constraints. The grid is a visualization and a regression check of the region.
@figure ../p1_observable_T1|Figure 2. Feasible stations for T1 are shown in green. The star marks the continuous optimum.|4.45
@table grid
The verification point (20.9, 14.9) m is 1.555635 m from B1 and has a T1 elevation of 27.037706°. It satisfies the corrected footprint and angle checks. Its sightline is blocked, so the location remains outside the observable region.
# 5. Continuous Best Station for T1
Maximizing Q = 1/r is equivalent to minimizing r for a visible station. T1 is 45 m above ground and the camera is at 2 m. The 80° elevation cap puts a lower bound on horizontal range.
@eq r ≥ (45 − 2)/tan 80° = 7.582060 m.
The feasible point closest to the dispatch center on the elevation-limiting circle is used to break ties. The objective on that circle is linear in the projection of each radial direction toward O. Accordingly, candidate minima occur toward O or at intersections with feasibility boundaries. We test the inset site edges, offset building edges and rounded corners.
The nearest footprint-feasible candidate lies on the east offset of B2 and passes the line-of-sight check. Both coordinates are rounded to six decimals on the feasible side of the elevation cap.
@table p1
An independent sweep of 360,000 directions on the limiting circle located its best sample about 0.13 mm from the continuous station. The sweep supports the boundary calculation. The analytic radius establishes the objective value.
# 6. Bearing Uncertainty and Accuracy Metric
Let sᵢ be the station coordinate and p the horizontal target coordinate. Independent bearing errors have standard deviation 1° at each station. Writing αᵢ for the nominal bearing and rᵢ for station-to-target range, the local derivative is perpendicular to the bearing direction and inversely proportional to range.
@eq Jᵢ = (−sin αᵢ, cos αᵢ)/rᵢ.       σₐ = π/180 rad.
@eq C = σₐ² (JᵀJ)⁻¹.       σmax = √λmax(C).
For a unit direction u, uᵀCu is the variance projected onto that direction. Maximizing this quantity over all u gives the largest eigenvalue. Its square root is therefore the longest standard-deviation axis of the local position uncertainty ellipse.
If the bearing directions are parallel or antiparallel, their derivatives are linearly dependent. The determinant depends on the squared sine of the intersection angle γ.
@eq det(JᵀJ) = sin²γ/(r₁²r₂²).
@eq B² = r₁² + r₂² − 2r₁r₂ cos γ.
The model becomes singular at 0° and 180°. Small angular separation amplifies bearing error. The baseline length B, ranges and angle are linked by the cosine rule. An isolated observability boundary does not by itself make the information matrix singular, but reduces the margin for perturbing a feasible station.
# 7. Proof of the T2 Accuracy Bound
Write JᵀJ as a sum of two rank-one terms. Each has weight 1/rᵢ². A unit vector perpendicular to the first row annihilates its contribution. Along this vector the Rayleigh quotient is at most 1/r₂². Interchanging the roles of the stations gives the symmetric bound.
@eq λmin(JᵀJ) ≤ min(1/r₁², 1/r₂²).
@eq σmax ≥ σₐ max(r₁,r₂) ≥ σₐ rmin.
Two stations at rmin and with perpendicular bearings make both information eigenvalues equal to 1/rmin². Consequently an admissible pair with this geometry attains the lower bound over the continuous feasible set.
@table bounds
Case A uses the elevation-limited radius (35 − 2)/tan 80°. Case B adds a stand-off requirement of 10 m. A sweep at one-degree resolution was used to find a feasible witness on each minimum-radius circle, with the second bearing fixed 90° from the first. The proof of global optimality comes from attaining the bound and does not depend on the sweep's resolution.
# 8. Station Selection and Travel for T2
Both witness pairs use two distinct vehicles. Straight segments to the proposed stations are checked as continuous line segments against conservative expanded rectangles. Because these rectangles contain the rounded vehicle offsets, clearing them certifies disk feasibility along the route.
@figure routes|Figure 3. Verified routes from V5 and V3. Dotted lines point toward T2.|4.05
@table pair
Each vehicle arrives within 30 s. Both sightlines and elevations are feasible. Table coordinates are rounded for display. Full precision and the exact radii and azimuths are recorded in problem2_1_results.json. Case A reaches a standard deviation of 0.101557 m, 1.38% below the original 0.102974 m grid result. Case B reaches 0.174533 m under its stand-off requirement.
# 9. Scheduling Variables and Timing
Three alerts require six station slots and there are five vehicles. At least one vehicle must be reused. A vehicle can proceed to its next assignment only after its preceding observation ends and the gimbal returns to the home state. The two vehicles assigned to the same observation must be distinct.
A route begins when the vehicle becomes available. After arrival, aiming time is the larger of the required azimuth and elevation rotations divided by the gimbal rate. The azimuth difference is measured along the shorter arc.
@eq Ready = departure + travel + max(|Δazimuth|, |Δelevation|)/30.
@eq Startⱼ = max(Readyⱼ,₁, Readyⱼ,₂).
@eq Next availability = Startⱼ + 5 s + reset time.
Early arrival by one partner need not advance the start if the other partner remains the critical vehicle. Waiting at one observation can delay any later assignment that shares the waiting vehicle. The objective is the latest start across all three alerts.
# 10. Full Grid Schedule Search
We keep every observable station on the 2.5 m grid. We test straight legs against the expanded building rectangles. The same nominal gimbal, synchronization and reset rules are used for the optimized schedule and both nearest-assignment comparators.
@table search
There are ten vehicle pairs per alert and six global start orders. The lower-bound search covers all 6,000 combinations. For each combination, optimistic travel uses Euclidean distance divided by speed. Single-vehicle chains enforce the full observation, reset and pointing delays. Pair readiness and chain bounds jointly constrain the latest possible start from below.
When five vehicles serve six slots, exactly one vehicle serves twice. We enumerate its two alerts, both partners and the independent third alert. The station combinations enforce the minimum pair separation. This case yields the global grid lower bound. The optimized plan realizes the bound to the displayed precision with feasible direct legs.
# 11. Schedule Results and Frozen Assignments
The full-grid schedule reaches a latest start of 10.835120 s. The original target-nearest rule is rerun on the same grid and returns 54.356447 s. The more demanding comparator selects stations closest to the vehicles' current positions and returns 26.249965 s.
@table schedule
@table assignment
The target-nearest rule takes the three visible stations with least horizontal range to the target and then minimizes pair readiness. The vehicle-nearest rule minimizes the larger of the two travel distances on the full grid, then their sum and pair readiness. Both heuristics use the fixed alert order T1, T2, T3 and update vehicle availability after an observation and reset.
The vehicle-nearest rule assigns V5 all three tasks in sequence. The optimized schedule gives T2 to a disjoint vehicle pair and lets V3 aim at T3 from its T1 station after the required reset.
# 12. Frozen Timeline and Vehicle Reuse
The frozen timeline shows travel, aiming, waiting and synchronous observation. V3 and V5 start T1 at 2.840461 s. V2 and V4 start T2 independently while V3 is preparing for its next observation. V3 remains at the same station and starts T3 with V1 at 10.835120 s.
@figure timeline|Figure 4. Frozen schedule by vehicle. Dark blocks show the five-second observations.|4.35
@table v3
The baseline records the complete assignment, route and event timestamps. The disturbance replay compares the whole frozen timeline in NO_DISTURBANCE.
# 13. Grid Optimality and Historical Comparison
For each use count, we minimize a lower bound on the latest start over the corresponding vehicle assignments and alert orders. For the five-vehicle case, the Euclidean relaxation keeps joint readiness and the 5 s observation and reset before the reused vehicle's second task. The minimizing value provides a lower bound on any route model using these stations and timing rules.
@table certificate
The verified feasible upper bound and conservatively rounded lower bound give the interval [10.835120137, 10.835120141] s. The lower endpoint uses downward-rounded integer nanoseconds on the decisive five-vehicle relaxation. The interval concerns the 2.5 m grid and the nominal timing model.
The historical 36.934013 s schedule gives a different execution state at disruption. Its 51 wins, 0 losses and 11 ties were measured against original retention using that historical baseline. The disturbance sections that follow use the new frozen schedule.
# 14. Linearized Pointing Error
Let s be cumulative vehicle travel. Independent isotropic position errors have standard deviation σp = 0.3 + 0.02s m. The target of the pointing analysis is 40 m away horizontally. For nominal azimuth φ, projecting the position perturbation onto the perpendicular direction gives the local pointing error.
@eq εloc ≈ (sin φ · δx − cos φ · δy)/40.
Independence gives variance (σp/40)². The equal coordinate variances make this result independent of azimuth. The gimbal zero error and the control error are also independent. Their standard deviations are 0.8° and 0.6°, respectively.
@eq Var(Δψ) = (σp/40)² + (0.8π/180)² + (0.6π/180)².
The variance and each term in this sum are in rad². The requirement is two-sided, so the normal approximation uses its 97.5th percentile to bound the standard deviation.
@eq √Var(Δψ) ≤ (5π/180)/1.959964.
The first-order travel limit is 66.922299 m. It serves as a useful test point for the nonlinear computation.
# 15. Nonlinear Pointing Probability
Because the position errors are isotropic, the nominal target direction can be rotated to the positive x-axis without changing the distribution. The bearing from the estimated position uses the longitudinal and lateral perturbations inside atan2.
@eq εloc = atan2(−δy, 40 − δx).
Conditional on the position errors, the combined gimbal perturbation is normal with standard deviation 1°. The success probability is the difference of its normal CDF values at the two angular limits, shifted by the nonlinear position-induced bearing error. The expectation over position errors is integrated by two-dimensional Gauss–Hermite quadrature. The problem wraps the total error to [−180°, 180°). The base angle from atan2 lies within ±180°, so reaching a different periodic acceptance window around ±360° requires at least 175° of added gimbal noise. With a 1° standard deviation, that Gaussian tail is far below the reported precision.
@figure probability|Figure 5. Nonlinear probability of staying within 5°. The marker shows the 95% root.|4.25
The computed 95% travel limit is 66.837258 m. At 80 m, the probability falls to 0.91506823.
# 16. Numerical Validation of the Error Model
The quadrature and Monte Carlo check use the same nonlinear bearing equation. The simulation draws position and gimbal errors and evaluates success on every trial. The quadrature instead integrates the conditional success probability over the position error distribution.
@table monte
The simulation uses estimated minus true position in both sampling modes. A northward 1 m position error with the target due east produces a negative bearing error, as the coordinate formula predicts. At the first-order test distance the Monte Carlo standard error is 0.000484. The frequency differs from quadrature by 1.84 standard errors.
The frequency is computed at a fixed distance and the root comes from quadrature. The probabilities a centimetre below and above the nonlinear result straddle 0.95. Positioning uncertainty therefore needs to be reduced if the vehicle must travel 80 m while keeping the same pointing reliability.
# 17. Positioning Specification at 80 m
Fix the traveled distance at 80 m and vary the positioning standard deviation until the computed probability reaches 0.95. For an error model σp(s) = a + bs, the resulting constraint is linear in a and b.
@eq a + 80b ≤ 1.636745 m,    a ≥ 0, b ≥ 0.
@figure feasible|Figure 6. Feasible positioning-error parameters at 80 m under the nonlinear model.
At a = 0.3 m, the drift rate must satisfy b ≤ 0.01670931. The sample design b = 0.005 gives probability 0.99958461 at 80 m. In the first-order variance decomposition at 80 m, vehicle positioning contributes 88.10%, gimbal zero offset 7.61% and the control error 4.28%. Reducing accumulated position error addresses the largest variance component.
# 18. Disturbance Inputs and Recovery State
A disturbance at 5 s can add an alert, withdraw a vehicle, interrupt communications, or combine these events. A failed vehicle leaves immediately without blocking travel. Each identity has probability 1/5 conditional on a single failure. During an outage, surviving vehicles continue the instructions available before recovery.
@table new_alerts
The alert positions and recovery times form a design set. The dispatcher restores each vehicle's position, travel progress and gimbal state from the frozen route and event history.
@table states
T1 has already started at 2.840461 s when the disturbance occurs. Its start is counted and protected from reassignment. A failure of V3 or V5 truncates that vehicle's own subsequent event record at 5 s. T1's previously observed joint start remains in the score.
# 19. Policies for Outstanding Alerts
## Original Retention
Surviving original assignments keep their vehicle pairs, stations and route order. An unstarted original assignment involving a failed vehicle is cancelled. For the new alert, this policy first chooses the two earliest available vehicles and finds a compatible station pair for them.
## Enhanced Retention
Original assignments follow the same rules. The new alert can be appended to any available pair after its remaining original tasks. Both retention policies use the same 150-entry candidate list for the new alert. This controls for the choice of eligible vehicles.
## Full Rescheduling
The search can change vehicles, stations and order for outstanding alerts. It uses a visibility graph on the expanded building corners and permits continuous local station adjustments subject to the same feasibility checks. The representative scenario protocol uses a fixed recorded seed and 400 iterations. All policies are scored by the same event replay.
# 20. Scoring and Scenario Traceability
Let N be the required alerts including a new alert, and k the alerts with an eligible synchronized start before 60 s. The completion fraction is η = k/N. The latest-start score is the maximum start when all alerts initiate and 60 s when any remain unstarted.
@eq Rank by larger η first, then smaller latest-start score.
Independent scoring uses arrival, pointing and joint-start events together with station geometry. The English appendix links each scenario ID to the three policy scores and vehicle timelines.
@table examples
The main comparison contains 62 designed scenarios and three verification runs. A no-outage control uses a decision time of 5 s and duration zero.
# 21. Outage Time and Policy Scores
The problem specifies an outage [5, t_rec] with recovery time t_rec in (5, 30] s. Its actual duration is t_rec minus 5 s, in (0, 25] s. The same sentence also states a duration range of [5, 30] s. We report the subset satisfying that wording as a check and retain the no-outage controls.
@table completion
@table sensitivities
The 62-case comparison includes 19 scenarios with recovery at 8 s and actual duration of 3 s. Removing these gives 43 cases with no outage or a 15 s or 25 s outage. The averages give equal weight to the included design cases.
Across all 62 scenarios, original and enhanced retention each have mean completion of 83.33%. Enhanced retention improves the latest-start score in 14 cases. Full rescheduling starts every alert in every case. Its remaining losses occur at equal completion.
# 22. Results by Outage Duration
The recovery groups differ in remaining time before 60 s. Their scores also depend on which original alerts have started, which vehicle has failed and which alert was added.
@figure outage|Figure 7. Full rescheduling compared with enhanced retention by actual outage duration.|4.35
@table groups
In C_20_only all three policies preserve the T1 start at 2.840461 s and reproduce all nominal starts. In C_8_only enhanced retention gives T3 its nominal start at 10.835120 s. The rescheduling run sends V2 to T3 after T2, so the last start moves to 25.311709 s.
# 23. Cases Favouring Enhanced Retention
In all eleven losses against enhanced retention, both policies start every required alert. The deciding metric is the latest start. Five of these cases also belong to the 43-case duration subset.
@table losses
In F_V5_only, T1 has already started at failure and V5 has no later assignment. Preserving the original subsequent routes keeps the last start at 10.835120 s. The rescheduling run releases V3 from T3 and queues that alert behind T2 on V2, moving the last start to 25.214331 s. The extra queue and relocation explain the delay in this case and in C_8_only.
# 24. Model Verification and Reproduction
A clean-directory run reads the same SHA-256-verified frozen file for all 65 scenarios. The two nominal schedule comparisons and all three disturbance policies can be reproduced with the supporting scripts. The release manifest binds the data, paper, appendix and independent audit to their verified outputs.
@table checks
The no-disturbance case reproduces the frozen events for all three policies. The duplicate C_20_only replay matches the full policy records. For the 20 scenarios with V3 or V5 failure, T1 retains its start and the failed vehicle has no events from 5 s onward.
The audit checks 195 policy-by-scenario traces, or 975 individual vehicle timelines, and reproduces the reported counts and timings. Exact circular clearance is used for the first-question station analysis. The scheduling model uses conservative expanded footprints.
# 25. Conclusions and References
Circular clearance adds 25 observable grid points for T1. For T2 a feasible orthogonal pair at the elevation-limited radius attains a 0.101557 m uncertainty bound. The full-grid schedule reaches a latest start of 10.835120 s within the certified discrete interval.
The nonlinear pointing calculation gives a 95% travel limit of 66.837258 m. With the new frozen schedule, full rescheduling starts every required alert in 62 design cases. It records 49 wins, 11 losses and two ties against enhanced retention. The corresponding duration-subset counts are 36, five and two.
## References
[1] ShuWei Cup Organizing Committee. 2026 ShuWei Cup, Problem B, official competition problem statement. 2026.
[2] OpenAI Codex, GPT-6.2 Sol, OpenAI, used on 20 and 21 November 2026.
## AI Tool Use Record
Codex assisted with numerical cross-checks, code edits, English organization, plotting and document layout. Example tasks were checking both interpretations of the outage wording against event records and organizing the verified four-question results into the manuscript and linked appendix [2].
Known included material comprises generated figures, the computed aggregate tables, edited scripts and this English working manuscript. The independent team review and rewriting required by the competition remain to be documented by the team before submission.

