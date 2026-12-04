# quadctl: quadcopter flight control in MuJoCo (PID vs LQR vs MPC)

**A Skydio X2 quadrotor in MuJoCo, flown by three controllers I wrote from scratch: cascaded PID, LQR with integral action, and a linear MPC with preview and rotor-limit constraints. Each one is fed by an error-state EKF and tested against gusts, payload changes and mass errors. When a rotor dies mid-flight, a gyro-residual detector and a "relaxed hover" controller keep the drone flying on three rotors ([jump to the rotor-failure section](#edge-case-a-rotor-dies-mid-flight)). In round 2, a failure-aware heading and a rollout-based emergency planner raise survival in a pillar slalom from 42/72 to 70/72, and to 68/72 with every controller running on ESKF-estimated state ([round 2](#round-2-replan-around-the-pillars-fly-a-failure-aware-heading-and-run-on-estimated-state)).**

![MPC flying a figure-8 with a 6 N side gust (red arrow)](media/figure8.gif)

*MPC tracking a 3 m × 2 m figure-8 at up to 2 m/s. At t = 7 s a 6 N gust hits from the side (red arrow). Orange is the flown trail and white is the reference.*

---

## Results at a glance

All numbers come from `python -m quadctl.experiments` and are stored in [`results/metrics.json`](results/metrics.json). The vehicle is the Menagerie Skydio X2 (1.325 kg, four rotors at 0–13 N each). Physics runs at 200 Hz, rotors have a 20 ms first-order lag, and the controllers run at 200 Hz (the MPC re-solves at 50 Hz).

| Metric | Cascaded PID | LQR + integral | MPC (preview) |
|---|---|---|---|
| 1 m lateral step: rise time 10–90 % | 0.90 s | 0.53 s | 0.53 s ¹ |
| 1 m lateral step: overshoot | 2.5 % | 1.5 % | 1.5 % ¹ |
| 1 m lateral step: settling (2 %) | 3.40 s | 1.13 s | 1.13 s ¹ |
| 0.5 m climb: overshoot / settling | 1.9 % / 1.63 s | 3.1 % / 4.27 s | 3.1 % / 4.33 s ¹ |
| Figure-8 RMSE, true state | 3.19 cm | 3.23 cm | **0.70 cm** |
| Figure-8 max error, true state | 4.48 cm | 4.58 cm | **1.03 cm** |
| Figure-8 RMSE, **ESKF-estimated state** (3 seeds) | 3.19 cm | 3.25 cm | **2.54 cm** |
| 6 N, 0.6 s gust: peak deviation | 25.5 cm | 24.1 cm | 25.0 cm |
| Gust: time to return within 5 cm | 1.50 s | 1.03 s | 1.04 s |
| +30 % payload picked up mid-hover: peak sag | 6.4 cm | 2.9 cm | 3.3 cm |
| Payload: time to return within 2 cm | 1.47 s | 0.71 s | 0.76 s |
| Figure-8 RMSE with true mass 0.6× … 2.4× nominal | 2.97 – 3.55 cm | 3.04 – 3.48 cm | 0.70 – 1.11 cm |
| Controller compute time per call, median ² | 0.17 ms | 0.13 ms | 4.7 ms per QP solve |

¹ A real vehicle can't know a step command in advance, so the step rows use **MPC without preview**. Without preview it behaves almost exactly like the LQR, which is expected: it has the same model and cost, and the rotor limits are never hit. With preview of the step, MPC reaches 0.39 s rise time, 0.5 % overshoot and 0.72 s settling. That isn't a fair comparison, so it's left out of the table. This only came to light when I plotted it: MPC began moving 0.4 s *before* the step.
² Measured on a shared M3 laptop with a load average of ~200 (other jobs were running), so the tail latencies are noisy. In an earlier, quieter profiling run the MPC solve took 2.3–2.6 ms median.

**Takeaways**
- PID and LQR+I track equally well once both are tuned to the same aggressiveness (~3.2 cm RMSE). LQR settles 3× faster on the lateral step.
- MPC's 4.5× tracking advantage comes from **preview**, i.e. knowing the future reference. It doesn't come from the constraints (no rotor saturated in any test) or from a better model.
- With realistic sensing (noisy IMU, 3 cm position fixes, gyro bias) most of the MPC advantage disappears (2.5 cm vs 3.2 cm). Estimation, not control, becomes the bottleneck.
- Online mass estimation made every controller insensitive to mass errors from 0.6× to 2.4×. A plain LQR without it (and without integral action) sags about 5 cm per +0.2× of mass error and reaches 36 cm at 2.4×.

| Step response | Figure-8 tracking |
|---|---|
| ![step](media/step_response.png) | ![figure8](media/figure8_tracking.png) |
| **Gust + payload** | **Mass mismatch** |
| ![gust](media/disturbance_rejection.png) | ![mass](media/mass_robustness.png) |

---

## Edge case: a rotor dies mid-flight

![Rotor 1 fails at t = 5 s in a pillar slalom: the cascaded PID flips and crashes, the fault-tolerant controller detects the failure, gives up yaw, and finishes the slalom and lands](media/rotor_failure.gif)

*Same flight, same failure (rotor 1 stops at t = 5 s, red dot). Left: the cascaded PID flips 0.75 s after the failure. Right: the detector isolates rotor 1 after 50 ms, the controller switches to "relaxed hover" (the airframe settles into a ~9.5 rad/s spin about a near-vertical axis), drifts up to 1.4 m from the path while the spin builds up, threads between two pillars, re-joins the path and lands at 0.40 m/s.*

### The problem
With one rotor gone, the remaining three cannot make zero roll torque, zero pitch torque, zero yaw torque *and* lift at the same time. On the X2 with rotor 1 dead, balancing roll and pitch forces rotor 3 to 0 N and leaves a 0.26 N·m yaw torque that nothing can cancel. Every controller above assumes full attitude control, so all of them flip over. In the sweep below the PID flipped in **72/72** runs and the LQR in 51/72. The other 21 LQR runs hit a pillar while tumbling.

### Approach ([`fault.py`](src/quadctl/fault.py))
1. **Detection and isolation from the gyro.** The detector predicts the body angular acceleration from the commanded thrusts (through the 20 ms motor model) and compares it with the differentiated gyro (with 0.005 rad/s white noise). A dead rotor *i* leaves a residual along a known direction, $-J^{-1}M_{:,i}\,f_i$. A least-squares fit per rotor gives a thrust-loss estimate. A fault is declared when the best-fitting rotor has lost > 50 % of its thrust (and > 1 N) for 4 consecutive samples (20 ms).
2. **Relaxed hover (Mueller & D'Andrea 2014).** Yaw is given up. The body spins at a constant rate about a body-fixed primary axis $\mathbf n$, so the time-averaged thrust points along $\mathbf n$. Steering $\mathbf n$ in the world then steers the vehicle, just like tilting a normal quad. The equilibrium (axis, spin rate, three thrusts) is solved numerically from the model's own inertia (including its product of inertia) and allocation matrix. The design choice is that the rotor opposite the dead one carries 30 % of its neighbours' thrust:

   | dead rotor | primary axis tilt from body z | spin rate | thrusts [N] |
   |---|---|---|---|
   | 1 / 2 | 3.8° | ±11.6 rad/s | 0 / 5.66 / 1.70 / 5.66 (and mirrored) |
   | 3 / 4 | 7.8° | ±15.2 rad/s | 1.71 / 5.70 / 0 / 5.70 (and mirrored) |

   The trim is checked against `mj_forward` in the tests: the angular acceleration is below 1e-3 rad/s².
3. **Reduced-attitude LQR.** State: body rates, the two tilt components of $\mathbf h = R^\top\mathbf d$ (the desired thrust direction seen from the body), and the three rotor thrusts. Inputs are restricted to the 2-D subspace that keeps the collective unchanged. The model is linearised numerically about the equilibrium, discretised at 200 Hz, and solved with DARE.
4. **Gain scheduling on spin.** Right after the failure the body isn't spinning yet, so the gyroscopic coupling that the equilibrium relies on is missing. Gains are computed at 0, 25, …, 125 % of the trim spin and interpolated on the measured spin.
5. **Position loop.** A world-frame PID (tilt-limited to 45°) produces the desired thrust direction $\mathbf d$ and the collective. At the switch it inherits the PID's integrator, which matters in wind (see below).
6. **Collective-preserving allocation.** Thrusts are projected onto the box $[0, 13]$ N *with the commanded sum held fixed* (bisection on a common shift). Plain clipping silently adds thrust (see "What failed").

**Plant change, stated up front:** MuJoCo's inertia-box fluid model gives a spinning X2 almost no yaw drag. A constant 0.15 N·m yaw torque was still spinning it up at 16 rad/s after 7.5 s, so the relaxed-hover equilibrium wouldn't exist. Real rotors produce a strong yaw drag torque when the airframe spins. For the rotor-failure experiments I add linear yaw damping, $c = 0.015$ N·m·s/rad, on the body-z joint DoF (`QuadSim(yaw_damping=...)`). Everything else in this README uses the unmodified model. The spin rates above depend directly on this number.

### Scenario and evaluation ([`fault_experiments.py`](src/quadctl/fault_experiments.py))
A spline slalom through 10 pillars (r = 0.15 m) at 1 m/s and 1.5 m altitude, then hover and land at 0.4 m/s. Along the reference, the rotor tips pass within **0.67 m** of the nearest pillar surface. The scenario follows the rotor-failure-in-clutter setting referenced in arXiv:2510.11306. I did not reproduce that paper's method or compare against its numbers.

- **Sweep:** 4 rotors × 6 failure times (t = 3.0 … 10.5 s, i.e. all along the slalom) × 3 seeds = **72 runs** per controller. The seeds only change the gyro noise and a 3 cm start offset, so they are near-duplicates. The real variation is which rotor fails and where.
- **Success:** the vehicle lands at the end with touchdown speed < 1 m/s. It must never touch a pillar (MuJoCo contact), the floor before the landing phase, or exceed 80° of tilt.
- **Sensing:** controllers get the true state. The detector sees a noisy gyro.

All numbers come from `python -m quadctl.fault_experiments` and are stored in [`results/fault_metrics.json`](results/fault_metrics.json).

| Scenario (72 runs each: 4 rotors × 6 failure times × 3 seeds) | Cascaded PID | LQR + I | **Fault-tolerant** |
|---|---|---|---|
| Pillar slalom, 1.5 m altitude: **landed safely** | 0/72 (72 flips) | 0/72 (51 flips, 21 pillar hits while tumbling) | **42/72 (58 %)**, 30 pillar hits |
| Same path, no pillars: landed safely | – | – | **72/72** |
| Slalom + 1.5 N steady wind + 4 N gust 0.5 s after the failure (stretch) | 0/72 | – | 39/72 (54 %), 33 pillar hits |
| Slalom at 0.6 m above the floor (stretch) | 0/72 (72 ground strikes) | – | 42/72, **0 ground strikes** (altitude loss median 0.26 m, max 0.31 m) |
| Detection delay (failure → isolated), median [min–max] | – | – | **50 ms** [45–70 ms] (incl. the 20 ms rotor spin-down) |
| Correct rotor isolated | – | – | 72/72 in every scenario |
| False alarms, 10 failure-free slaloms with wind + gust | – | – | 0/10 |
| Time from failure to flip (baseline) | median 0.67 s | median 0.91 s | – |
| Max deviation from the path after the failure, median / max | – | – | 1.49 m / 1.76 m |
| Tracking RMS once recovered (failure + 3 s until landing), median / max | – | – | 7.3 cm / 12.2 cm (wind: 13.2 / 23.2 cm) |
| Touchdown speed (survivors) | – | – | 0.40 m/s |

![Top view and error over time for the GIF scenario](media/rotor_failure_example.png)

**What the numbers say**
- **Survival without obstacles is 72/72.** Every failure, at every point of the path and for every rotor, ends in a controlled landing. After recovery the path is tracked to 7 cm RMS while spinning (measured steady spin in hover: 9.5 rad/s with rotor 1 or 2 dead, 12.2 rad/s with rotor 3 or 4).
- **In clutter, the first second decides.** Every pillar strike happened 0.75–0.96 s after the failure, during the spin-up transient. None happened while re-tracking the path. Whether a run survives depends almost entirely on *where* the rotor dies. All 36 failures at t ≥ 7.5 s survived, while every failure at t = 3.0 s and t = 6.0 s (the two tightest gaps) hit a pillar.
- **The transient drift (~1.5 m) is physical, not a detection problem.** Before the spin builds up, the rotation that tips the dead rotor's side down can only be stopped by the dead rotor or by negative thrust on the opposite one. The X2 model carries 1 kg of its 1.325 kg in the four rotor bodies at the arm tips, so $J_z$ = 0.06 kg·m². The maximum yaw torque near hover is 0.26 N·m, which gives about 4 rad/s² of spin-up, so the airframe needs about a second before the gyroscopic coupling lets the controller hold the axis. Cutting the detection delay from 45 ms to 10 ms only reduced the hover drift from 1.40 to 1.22 m (rotor 1) and from 1.54 to 1.52 m (rotor 3).
- **Clearance needed.** Pushing the pillars away from the path (seed 0, 24 runs each) raises survival as follows:

   | rotor-tip clearance to the nearest pillar along the path | 0.67 m (default) | 0.92 m | 1.17 m | 1.42 m | 1.67 m |
   |---|---|---|---|---|---|
   | landed | 14/24 | 17/24 | 19/24 | 22/24 | 23/24 |

### What failed and how I fixed it (rotor failure)
All drift numbers are maximum horizontal deviations in hover tests (2–3 m altitude) with rotor 1 / rotor 3 failing, measured during development.
1. **No yaw drag in the plant.** In my first spin-up test, a constant 0.15 N·m yaw torque accelerated the X2 at ~2 rad/s², and it was still accelerating at 16 rad/s after 7.5 s. MuJoCo's fluid drag is negligible for yaw, so relaxed hover had no equilibrium. *Fix:* explicit yaw damping (see the plant-change note above). This is a modelling assumption, not a controller trick.
2. **A single LQR gain designed at full spin crashed every case** once the rate reference followed the measured spin (4/4 flips in hover tests). At zero spin the gyroscopic terms the gain relies on aren't there yet. *Fix:* gain scheduling on spin rate. This survived 4/4, but with **3.4 m / 3.1 m** of drift.
3. **Clipping a negative command to 0 N adds thrust.** Right after the failure the LQR asks the opposite rotor for negative thrust. Clipping it to 0 raised the collective (both remaining neighbours were commanded to the 13 N limit), so the drone *climbed* 0.56 m and shot sideways at up to 4.7 m/s. *Fix:* project the thrusts onto the box with the collective held fixed. Drift fell from **3.35 / 3.05 m** to **2.45 / 2.64 m**.
4. **Equilibrium choice and tilt limit.** Putting less thrust on the opposite rotor (ρ = 0.5 → 0.3) means faster spin and more yaw torque during spin-up: **1.89 / 2.13 m**. Raising the outer-loop tilt limit from 25° to 45° lets the position loop use the authority it gets back once spinning: **1.44 / 1.55 m**. In the clutter sweep, the 25° limit survives 10/24 instead of 14/24 (ablation below).
5. **Wind offset after the switch.** With a 1.5 N crosswind, the recovered vehicle sat **32 cm** off the path (median RMS, seed 0). Its position integrator restarted from zero and winds up slowly. *Fix:* hand the nominal PID's integrator (which already holds the wind offset) to the relaxed-hover controller at the switch. That gave **13 cm**.
6. **Ideas that did not help** (clutter sweep, seed 0, 24 runs each; see `ablation` in the JSON):

   | variant | landed (of 24) | max deviation, median |
   |---|---|---|
   | default (tilt limit 45°) | 14 | 1.52 m |
   | collective × cos(tilt error)^0.5 | 14 | 1.44 m |
   | collective × cos(tilt error)^1 | 12 | 1.63 m |
   | collective × cos(tilt error)^2 | 1 | 1.77 m |
   | +30 % collective while spinning up | 14 | 1.46 m |
   | +100 % collective while spinning up | 13 | 1.55 m |
   | tilt limit 25° | 10 | 2.18 m |
   | tilt limit 60° | 14 | 1.38 m |

   Scaling the collective down while tilted trades sideways drift for altitude loss. In hover tests (with the earlier ρ = 0.5 trim), exponent 1 cut the rotor-1 drift from 2.45 to 1.57 m but lost 2.75 m of altitude, and in the clutter sweep it made survival worse. A collective boost for a faster spin-up did not reduce the drift either (1.46–1.55 m against 1.52 m).

### Limitations (rotor failure)
- Simulation only. The yaw damping value is assumed, not identified, and it sets the spin rate.
- No sensor model for the controllers (true state). The detector has gyro noise only (no bias drift, no vibration). It saw 0 false alarms in 10 no-failure flights with wind and gusts, but that is a small sample. *(Addressed in round 2: everything also runs on the ESKF.)*
- In the closed loop the vehicle settles on a different member of the equilibrium family than the designed trim. Measured in hover: 9.5 / 12.2 rad/s spin and 9.0° / 14.8° body tilt, against the trim's 11.6 / 15.2 rad/s and 3.8° / 7.8° axis tilt. MuJoCo's fluid drag isn't in the design model, and there is no integral action on the reduced attitude. It still hovers within 5 cm.
- No obstacle awareness: after the failure the vehicle simply tries to re-join the original path. A planner that knows the drift direction (toward the dead rotor's arm) could pick a safer re-entry. That is the obvious next step. *(Addressed in round 2, below.)*

---

## Round 2: replan around the pillars, fly a failure-aware heading, and run on estimated state

![Rotor 2 fails at t = 3 s just before the tightest gate. Left: the round-1 fault-tolerant controller tries to re-join the path and hits a pillar. Right: the round-2 controller flies a failure-aware heading, replans to an emergency landing spot in free space, and lands](media/rotor_failure_replan.gif)

*Same slalom, same failure: rotor 2 stops at t = 3.0 s (red dot), just before the gate at x = −1.5 m. **Left (before, round 1):** relaxed hover that tries to re-join the original path. It spins up, drifts sideways into the gate and hits a pillar 0.86 s after the failure. **Right (after, round 2):** the vehicle has been flying with its body y axis along the path. The detector isolates the rotor after 50 ms, and the planner picks an emergency landing spot behind the vehicle in free space and a reduced-agility path to it (green line and dot). The twin rollout predicted 0.67 m of rotor-tip clearance and the flight got 0.68 m. It touches down at 0.40 m/s.*

Round 1 left two gaps. In clutter only 42/72 runs survived, and the controllers were fed the true state. Round 2 fixes both. Everything below uses the same 72-run protocol (4 rotors × 6 failure times × 3 seeds), the same success criterion and the same plant. All numbers are in [`results/fault_metrics.json`](results/fault_metrics.json) under `round2`. The round-1 numbers in the same file (`clutter`, `clutter_wind`, `clutter_low`, …) are kept unchanged for comparison.

### Results

| Pillar slalom (72 runs each) | state fed to controllers | landed | pillar hits |
|---|---|---|---|
| *Round 1:* relaxed hover, re-join the path, yaw 0 | true | *42/72 (58 %)* | *30* |
| + failure-aware heading only | true | 63/72 (88 %) | 9 |
| + post-failure replanning only (yaw 0) | true | 61/72 (85 %) | 11 |
| **+ heading + replanning (round 2, "FT+R")** | true | **70/72 (97 %)** | 2 |
| *Round 1* controller on the ESKF | **ESKF** | 39/72 (54 %) | 33 |
| **Round 2 (FT+R) on the ESKF** | **ESKF** | **68/72 (94 %)** | 4 |
| Round 2 with a ~5× cheaper planner ⁶ | true | 70/72 (97 %) | 0 (2 flips) |

| Other scenarios (72 runs each) | round 1 (true state) | round 2, true state | round 2, ESKF |
|---|---|---|---|
| Same path, no pillars | 72/72 | 72/72 | – |
| Slalom + 1.5 N wind + 4 N gust 0.5 s after the failure | 39/72 (33 pillar hits) | **68/72** (2 pillar hits, 2 flips) | 65/72 (3 pillar hits, 4 flips) |
| Slalom at 0.6 m altitude | 42/72 (0 ground strikes) | **70/72** (2 pillar hits, 0 ground strikes) | 67/72 (5 pillar hits, 0 ground strikes) |
| False alarms, 10 failure-free slaloms with wind + gust | 0/10 | 0/10 | 0/10 |

| Round 2 (FT+R), clutter | true state | ESKF |
|---|---|---|
| Detection delay, median [min–max] | 50 ms [45–70] | 55 ms [50–75] |
| Correct rotor isolated | 72/72 | 72/72 |
| Tracking RMS before the failure, median / max | 1.3 / 2.0 cm | 3.4 / 5.0 cm |
| Position-estimate error (RMS over the flight), median / max | – | 1.5 / 2.0 cm |
| Tracking RMS once recovered (failure + 3 s until landing), median / max | 7.4 / 14.3 cm | 10.3 / 22.9 cm |
| Smallest rotor-tip clearance of any survivor | 7.3 cm | −4.1 cm ⁴ |
| Touchdown speed, median | 0.40 m/s | 0.40 m/s |
| Planner: rollouts per plan, median | 43.5 | 43.5 |
| Planner: \|predicted − flown\| clearance ⁵, median / max | 2.0 / 24.8 cm | 3.2 / 47.8 cm |
| Planner: Python wall-clock time per plan, median / max ³ | 6.8 / 15.3 s | 6.6 / 18.1 s |

³ Simulated time is paused while the planner runs. The plan is modelled as arriving 100 ms after detection, and the vehicle brakes in the meantime. The wall-clock time was measured with 3 sweep workers on a laptop shared with other jobs (load average 20–27), so it says more about pure-Python rollouts than about the method. It is still far from real time, see the limitations.
⁴ A survivor can score below 0 by the cylinder-vs-tip-circle metric without touching anything in MuJoCo (the metric treats the rotor disk as a full circle at every yaw angle).
⁵ "Predicted" is the chosen plan's rollout score: the minimum rotor-tip clearance over the 1.6 s rollout, or the tilt-risk term when that is smaller. "Flown" is the minimum clearance over the whole flight.
⁶ `FAST_PLANNER`: 4 rings × 8 directions, one agility profile, 1.2 s rollouts checked every 4th step. Median 5 rollouts and 1.4 s per plan (max 2.9 s), against 43.5 rollouts and 6.8 s. It survives just as often, but with less margin: median flown clearance 0.43 m against 0.55 m, and 12 runs under 0.15 m against 6. Its two losses are the same rotor-3 / 4.5 s cases, this time as flips.

**What the numbers say**
- **Most of the gain comes from where the drift goes, not how big it is.** The spin-up drift is still about 1.4 m (median max deviation 1.38 m, against 1.49 m in round 1). The round-2 vehicle simply arranges for the drift to go somewhere free. The first-round failures at t = 3.0 s and 6.0 s (0/24 survived) are now 24/24.
- **Heading and replanning fix different failures**, so they add up. The heading alone leaves 9 strikes (rotor 4 at 3.0 s, rotor 2 at 7.5 s, …) and replanning alone leaves 11. Together only 2 are left, both rotor 3 at 4.5 s (seeds 1 and 2). In those two the planner *knew* it had no safe option: its best candidate predicted −0.22 m of clearance.
- **Estimation costs 2 runs.** Both ESKF-only losses (rotor 2 at 7.5 s, seeds 1 and 2) were plans predicted safe at +0.35 m that then hit. The twin starts from the *estimated* state, and a few centimetres of position/velocity error right before a ~1.4 m drift were enough to turn a predicted pass into a strike. Nominal tracking goes from 1.3 to 3.4 cm RMS, which matches the round-1 figure-8 result: with 3 cm position fixes, estimation is the bottleneck.
- **Wind and the low pass.** Round 2 lifts the wind + gust stretch from 39/72 to 68/72 and the 0.6 m pass from 42/72 to 70/72, still with no ground strikes. Wind adds a failure mode round 1 never showed: 2 flips (4 on the ESKF). The twin plans without wind, so its prediction error grows from a 2 cm median in calm air to 9 cm in wind (11 cm on the ESKF). A 4 N gust arriving 0.5 s into the spin-up can push the airframe past 80°.
- **Open space stays at 72/72.** With nothing to prune against, the planner runs ~240 rollouts per plan there (26 s median wall time), because only the tilt term separates the candidates.
- **Detection on the estimated gyro works.** It sees the noisy, biased gyro after the ESKF's bias correction. The delay grows by 5 ms, and isolation is still 72/72.

### How round 2 works ([`replan.py`](src/quadctl/replan.py), [`fault_experiments.py`](src/quadctl/fault_experiments.py))
1. **Failure-aware heading (nominal flight, cheap).** An open-space hover test showed that the X2's spin-up drift is almost entirely along **body ±y**: about 1.3 m sideways and at most 0.7 m along x, toward the side of the dead rotor. That is the direction of the arms' longer lever (0.18 m in y against 0.14 m in x). In round 1 the vehicle flew at yaw 0, so body y pointed *across* the path, straight at the gate pillars. Round 2 points body x at the path heading + 90° (`SlalomThenLand(yaw_offset=π/2)`), so a failure drifts the vehicle *along* the corridor, forward through the gate or back the way it came. This costs nothing in nominal flight, since tracking RMS stays at 1.3 cm.
2. **Post-failure replanning to an emergency landing spot.** When the detector fires:
   - *Candidates:* landing spots on 6 rings (0–3 m) × 16 directions around the braking point, at cruise altitude. A spot needs ≥ 0.6 m of rotor-tip clearance.
   - *Reduced-agility reference* for each spot: keep braking (2 m/s²) for the 100 ms planning latency, then a quintic to the spot with one of three agility profiles (brake 2 m/s², 1 m/s², 0.6 m/s / brake 2 m/s², 2 m/s², 1 m/s / brake 3 m/s², 1 m/s², 0.6 m/s), hover 1.5 s, then descend at 0.4 m/s. A reference that passes closer than 0.3 m to a pillar is dropped.
   - *Rollout on a twin:* each surviving reference is flown for 1.6 s, which covers the window where every round-1 strike happened, by a deep copy of the relaxed-hover controller on a **pillar-free copy of the MuJoCo model, without wind**. The rollout starts from the state at detection. This is what predicts the spin-up drift for each specific command, which no geometric planner can do.
   - *Score* = min(predicted rotor-tip clearance during the rollout, geometric clearance of the rest of the reference − 0.15 m tracking allowance, 0.03 m/° × (75° − peak tilt)). The highest score wins. Rollouts are pruned as soon as they fall below the best score so far, and candidates are tried in order of geometric clearance.
   - After the plan, the relaxed-hover controller tracks the plan instead of the original path, and the landing is judged against the plan's own descent time.
3. **Nominal path inflation, considered and dropped.** The two binding gates (x = ±1.5 m) are 2.4 m wide. Through their centres the best possible rotor-tip clearance is 0.69 m, and the path already has 0.67 m. Inflation is cheap only where it doesn't matter.
4. **Estimated state.** `Scenario(estimated=True)` runs the existing ESKF (noisy, biased gyro and noisy accelerometer at 200 Hz, 3 cm position fixes and 0.02 rad heading at 50 Hz). The nominal PID, the detector, the relaxed-hover controller and the planner's initial state all use the estimate. Success, contacts and clearances are judged on the true state.

### What failed and how I fixed it (round 2)
1. **Replanning alone barely helped where it mattered.** With yaw 0, seed 0 went from 14/24 to 18/24, but for the t = 3.0 s failures *every* one of ~24 candidate plans was predicted to strike (best predicted clearance −0.21 to −0.38 m). During the first ~0.8 s the drift is set by physics, not by the reference. *Fix:* I measured where the drift goes (body ±y, see above) and flew a heading that sends it along the corridor. Heading alone gave 22/24 on seed 0 and heading + replanning 24/24.
2. **The planner picked a near-flip.** With a clearance-only score it chose a 2 m retreat, rotor 3 at 4.5 s. The real flight went through a **77° tilt** (3° from the crash limit) and a 5.5 m excursion before it landed. The twin had predicted that excursion, but the score only looked at clearance. *Fix:* peak rollout tilt enters the score (0.03 m per degree below 75°, and > 80° counts as a crash).
3. **Removing the planning latency made results *worse*** (10/12 instead of 12/12 on the 12 hardest seed-0 runs). With latency 0 the candidate references start from a different state and happened to contain no good option. So the outcome hinged on **how diverse the candidate set was**. A harder brake alone (4 m/s²) landed only 6/12. *Fix:* try every spot with three agility profiles. Mean flown clearance on those 12 runs went 0.347 → 0.379 m (two profiles) → 0.414 m (three).
4. **No reference can beat the drift in hover.** As a unit-test idea I put a single pillar 1.5–2.1 m beside a *hovering* vehicle. The round-1 controller and the replanner got the same clearance (within 4 cm) at every distance. Without forward speed there is nothing to redirect in the first second. The replanner pays off in the slalom because it decides what happens to the 1 m/s of momentum.

### Limitations (round 2)
- **The planner is not real-time.** The default takes ~7 s of Python per plan (~45 rollouts × 320 steps), and the cheap configuration 1.4 s, against the 100 ms latency budget the simulation assumes. That is 14–70× too slow. Options: a C++ rollout (MuJoCo itself is ~8 µs per step here; the Python controller is ~115 µs), or a library of drift primitives per rotor and entry velocity precomputed offline (the drift is translation- and yaw-invariant), so that online planning becomes a collision check.
- **The twin is the plant.** The rollouts use the same MuJoCo model as the simulator, minus pillars and wind. Real model error (yaw damping, rotor aerodynamics) would widen the 2–3 cm prediction error. The two ESKF losses show how little state error it takes.
- **The heading trick is specific to this airframe and corridor.** It relies on the X2's drift being mostly along body y, and on the free direction being along the path. In an open field with obstacles on all sides it buys nothing, and replanning has to carry the load.
- **Known obstacle map.** The pillars are assumed known exactly (no perception), and the planner only considers landing spots within 3 m at cruise altitude.
- Everything else from round 1 still applies: assumed yaw damping, simulation only, and a sensor model without delays or vibration.

---

## Architecture

```mermaid
flowchart LR
    T["Trajectory<br/>p, v, a, ψ (figure-8 / step / hover)"] --> C
    subgraph C["Controller (one of)"]
        direction TB
        PID["Cascaded PID<br/>pos PID → SO(3) attitude P → rate PI → mixer"]
        LQR["LQR + integral<br/>u = u_ff − K·x̃ (heading frame)"]
        MPC["Condensed linear MPC<br/>OSQP, N=25 @ 50 Hz, 0 ≤ f ≤ 13 N"]
    end
    M["Mass estimator<br/>m̂ = T / a_z (accelerometer)"] --> C
    C -->|"4 rotor thrusts"| S
    subgraph S["MuJoCo plant (Skydio X2, Menagerie)"]
        direction TB
        ACT["motor lag τ = 20 ms<br/>(added via MjSpec)"] --> RB["6-DoF rigid body + fluid drag"]
        W["gusts / payload<br/>xfrc_applied, body_mass"] --> RB
    end
    S -->|"gyro, accel @200 Hz<br/>position, yaw @50 Hz (+noise, bias)"| E["Error-state EKF<br/>p, v, q, gyro bias"]
    E -->|"estimated state"| C
    E --> M
    L["mjd_transitionFD<br/>A, B at hover"] -.-> LQR
    L -.-> MPC
```

## How it works

### Plant: what the Menagerie model actually is
I read [`x2.xml`](src/quadctl/assets/skydio_x2/x2.xml) before designing anything. Each rotor is a `motor` actuator on a site with `gear = [0 0 1 0 0 ±0.0201]`. The control input is therefore **thrust in newtons along body z** (range 0–13 N), and each newton of thrust also produces 0.0201 N·m of reaction torque about z, with alternating sign. The allocation matrix is built from the model itself rather than hard-coded: site positions relative to the body CoM (which sits 5.4 cm above the body origin), plus the gears:

$$
\begin{bmatrix} T \\ \tau_x \\ \tau_y \\ \tau_z \end{bmatrix} =
\begin{bmatrix} 1 & 1 & 1 & 1 \\ -0.18 & 0.18 & 0.18 & -0.18 \\ 0.14 & 0.14 & -0.14 & -0.14 \\ -0.0201 & 0.0201 & -0.0201 & 0.0201 \end{bmatrix}
\begin{bmatrix} f_1 \\ f_2 \\ f_3 \\ f_4 \end{bmatrix}
$$

The Menagerie motors respond instantly, which no real motor does. `build_model()` uses `MjSpec` to turn them into first-order filters (`dyntype=filterexact`, τ = 20 ms). The rotor thrusts then become 4 extra states in the dynamics.

Rigid-body dynamics (world-frame position, body-frame rates):

$$
m\ddot{\mathbf p} = R\,\mathbf e_z \textstyle\sum f_i - m g\,\mathbf e_z + \mathbf F_\text{drag} + \mathbf F_\text{gust},\qquad
J\dot{\boldsymbol\omega} = \boldsymbol\tau - \boldsymbol\omega\times J\boldsymbol\omega,\qquad
\dot f_i = (u_i - f_i)/\tau_m
$$

### 1. Cascaded PID ([`controllers/pid.py`](src/quadctl/controllers/pid.py))
- **Position loop (PID + feed-forward):** $\mathbf a_\text{cmd} = \mathbf a_\text{ref} + K_p\mathbf e_p + K_d\mathbf e_v + K_i\!\int\!\operatorname{sat}(\mathbf e_p)$, tilt-limited to 35°.
- **Thrust and attitude set-point:** $\mathbf F = \hat m(\mathbf a_\text{cmd} + g\mathbf e_z)$. The collective thrust is $T = \mathbf F\cdot R\mathbf e_z$. The desired attitude $R_d$ aligns body-z with $\mathbf F$ at heading $\psi_\text{ref}$ (differential flatness, so no small-angle assumption).
- **Attitude loop:** a P controller on the SO(3) error $\mathbf e_R = \tfrac12(R_d^\top R - R^\top R_d)^\vee$ that outputs rate set-points.
- **Rate loop:** PI with gyroscopic compensation, $\boldsymbol\tau = J(K_\omega \mathbf e_\omega + K_I\!\int\!\mathbf e_\omega) + \boldsymbol\omega\times J\boldsymbol\omega$.
- **Mixer:** inverts the 4×4 allocation. When rotors saturate, roll/pitch take priority: yaw torque is shed first, then the collective is shifted.

### 2. LQR on the linearised hover model ([`linearize.py`](src/quadctl/linearize.py), [`controllers/lqr.py`](src/quadctl/controllers/lqr.py))
- **Linearisation:** `mujoco.mjd_transitionFD` on the full MuJoCo step at hover gives a discrete $(A, B)$ with 16 states $[\delta\mathbf p, \delta\boldsymbol\theta, \mathbf v, \boldsymbol\omega, \mathbf f]$. The rotation is in MuJoCo's tangent space. A hand-derived continuous model ($\dot v_x = g\theta_y$, $\dot v_y = -g\theta_x$, $\dot{\boldsymbol\omega} = J^{-1}M_\tau\,\delta\mathbf f$, …), discretised with a matrix exponential, is cross-checked against it in the tests.
- **Integral action:** three integral-of-position-error states are appended, and the discrete Riccati equation is solved (`scipy.linalg.solve_discrete_are`). The 19-state closed loop has max |eig| = 0.9991 < 1.
- **Control law:** $\mathbf u = \mathbf u_\text{ff} - K\tilde{\mathbf x}$. The error $\tilde{\mathbf x}$ is measured against a feed-forward equilibrium: the attitude that points thrust along $\mathbf a_\text{ref} + g\mathbf e_z$, with $u_\text{ff} = \hat m\lVert\mathbf a_\text{ref} + g\mathbf e_z\rVert/4$.
- **Yaw handling:** the hover dynamics are invariant to rotation about world z, because gravity is yaw-symmetric and drag is body-fixed. So I rotate the position and velocity errors into the *reference heading frame*, $R_z(\psi_\text{ref})^\top\mathbf e$, and take the attitude error as `mju_subQuat(q, q_ref)`. One gain matrix computed at ψ = 0 then works exactly at any heading, which is equivalent to gain scheduling over yaw with no table. The ablation shows why this matters: a naive world-frame LQR flies fine at 0°, misses by 14 cm at 45°, and **crashes at 90° and 180°**. The heading-frame version ends within 1.2 cm at every heading.

### 3. MPC, the stretch goal: **done** ([`controllers/mpc.py`](src/quadctl/controllers/mpc.py))
- **Model:** the same FD model plus integral states, lifted exactly (zero-order hold) from 200 Hz to a 50 Hz MPC step.
- **Horizon:** 25 steps (0.5 s), with the DARE solution as terminal cost.
- **Constraints:** hard rotor limits $0 \le f_i \le 13$ N.
- **Preview:** the reference over the horizon is sampled from the trajectory, including the feed-forward attitude and thrust.
- **Solver:** the QP is **condensed**, so only the 100 rotor commands are decision variables and the constraints are simple boxes. It is set up once in OSQP and warm-started, and each solve only updates the linear term and bounds.

### State estimation ([`estimation.py`](src/quadctl/estimation.py))
- **Sensors:** MuJoCo's own `gyro`/`accelerometer` sensors at 200 Hz, with Gaussian noise (0.005 rad/s, 0.1 m/s²) and a random constant gyro bias (σ = 0.02 rad/s). Position fixes (σ = 3 cm) and heading (σ = 0.02 rad) arrive at 50 Hz.
- **ESKF:** an error-state EKF propagates $(\mathbf p, \mathbf v, q, \mathbf b_g)$ with the IMU and corrects with position and heading. It keeps a 12-state error covariance with the tilt error coupled into velocity ($-R[\mathbf f]_\times$). That coupling is what makes roll and pitch observable from the position fixes.
- **Rotor thrust:** not measured. The estimator propagates the known motor model from the commands.
- **Mass estimator:** ([`adaptation.py`](src/quadctl/adaptation.py)) the accelerometer's body-z specific force is $a_z = T/m$, so $\hat m$ is a low-pass of $T/a_z$ ($\tau$ = 0.3 s). This is the same idea as PX4's hover-thrust estimator.

### Disturbances
- **Gusts:** 1-cosine force profiles applied through `data.xfrc_applied`.
- **Payload:** `model.body_mass` and `body_inertia` are scaled at runtime, while the controllers keep the nominal values.

---

## What failed, and how I fixed it

Each of these happened during development, and the numbers come from the runs where they showed up.

1. **Integrator windup made the step response ring for seconds.** With plain clamped integrators, the 1 m step overshot by **10.7 % (PID) and 7.1 % (LQR+I)** and never settled into the 2 % band within 7.5 s.
   - *First fix:* only integrate when the error is below 25 cm. This fixed the step but created a worse bug. After a +30 % payload the PID sagged **48 cm and stayed there forever**, because the error never came back inside the zone, so the integrator never switched on.
   - *Final fix:* saturate the error at 10 cm *before* integrating (`integrate_clipped`). Overshoot fell to 2.5 % / 1.5 %, and persistent offsets are still integrated away.
2. **Integrators alone are too slow for a payload pickup.** Even with the windup fix, +30 % mass gave a **23.6 cm** sag (PID) that hadn't returned within 2 cm after 5 s.
   - *Fix:* the accelerometer mass estimator feeding the thrust feed-forward. Sag dropped to **6.4 cm** with recovery in **1.47 s** (LQR: 6.6 → 2.9 cm).
3. **MPC plus mass adaptation left a slowly decaying altitude offset** (6.98 s to return within 2 cm). The QP's rotor-state coordinates were still centred on the *nominal* hover thrust while the feed-forward used $\hat m$, so the optimiser saw an inconsistent equilibrium and compromised between them.
   - *Fix:* re-centre the linearisation point and the input bounds on $\hat m g/4$ at every solve. Recovery became **0.73 s**.
4. **cvxpy MPC was too slow for 50 Hz.** My first version (`quad_form` on parameter-shifted states) wasn't DPP-compliant, so cvxpy re-canonicalised every solve and 26 s of simulation took **115 s**. Rewriting it as DPP (`sum_squares`) still took **~49 ms median per solve** on the figure-8.
   - *Fix:* condense the QP by hand and call OSQP directly. That runs at **2.3–2.6 ms median** with identical results. cvxpy was dropped as a dependency.
5. **The "accelerometer measures gravity" complementary filter doesn't work on a multirotor.** In flight the accelerometer reads thrust/m along body z regardless of tilt, so a Mahony-style filter pulls the attitude estimate toward level. On the figure-8 it gave **6.0–6.7° RMS attitude error** and **21–32 cm** tracking RMSE. The ESKF, where tilt becomes observable through the position fixes, gets **0.36–0.37°** and **2.5–3.3 cm**. Both filters are in the repo, and the complementary one is kept as a baseline.
6. **My hand-derived linearisation didn't match MuJoCo's**, which the FD-vs-analytic test caught.
   - The thrust→rate entries differ by ~13 %. MuJoCo's semi-implicit Euler applies the actuator state at the start of the step, while my matrix exponential integrates the decaying filter exactly.
   - There is also a small coupling from rotor thrust into horizontal velocity. MuJoCo's free-joint position is the **body origin, which sits 5.4 cm below the CoM**, so angular acceleration moves it. The same effect explains the ~1 cm *backwards* dip at the start of every lateral step (see the step plot).
   - I kept the FD model for control, since it is what the simulator actually does, and the test checks the two agree within these known differences.
7. **The naive LQR crashed when yawed** (see the yaw-handling section above).
8. **Unfair MPC step comparison** (footnote ¹). MPC with preview "saw" the step coming. Step metrics now use MPC without preview.

## How to run

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[media,dev]"

pytest -q                                   # 33 tests, ~15-25 s
python -m quadctl.experiments               # all experiments -> results/metrics.json + media/*.png (~10 min)
python -m quadctl.experiments --only step figure8   # a subset
python -m quadctl.render --controller MPC   # media/figure8.gif (PID / LQR also available)
python -m quadctl.fault_experiments         # round-2 sweeps (heading, replanning, ESKF, wind, low) -> results/fault_metrics.json["round2"]
                                            #   (~50 min with --jobs 3 on a loaded laptop; the planner is pure-Python rollouts)
python -m quadctl.fault_experiments --only clutter hover wind low nominal clearance ablation   # round-1 sweeps (~8 min)
python -m quadctl.render --rotor-failure    # media/rotor_failure.gif (round 1: PID vs fault-tolerant)
python -m quadctl.render --replan           # media/rotor_failure_replan.gif (round 1 vs round 2)
```

Minimal use:

```python
import numpy as np
from quadctl.sim import QuadSim
from quadctl.controllers.lqr import LQRController
from quadctl.trajectory import Figure8
from quadctl.simulate import run

sim = QuadSim()                                   # Skydio X2, 200 Hz, 20 ms motor lag
ctrl = LQRController(sim.nominal, sim.dt)         # linearises MuJoCo with mjd_transitionFD
sim.reset(np.array([0, 0, 1.5]))
log = run(sim, ctrl, Figure8(np.array([0, 0, 1.5])), duration=18.0)
```

On headless Linux set `MUJOCO_GL=egl` (CI does this). The tests don't render.

## Repository layout

```
src/quadctl/
  sim.py            MuJoCo wrapper: model build (MjSpec motor lag, optional yaw damping and pillars), params/allocation
                    from XML, gusts, mass scaling, rotor failure injection, obstacle contact check
  linearize.py      mjd_transitionFD and hand-derived hover models, ZOH lift
  mixer.py          allocation inverse with saturation priority
  controllers/      pid.py, lqr.py, mpc.py
  estimation.py     sensor noise models, ESKF, complementary-filter baseline
  adaptation.py     accelerometer-based mass / hover-thrust estimator
  trajectory.py     hover, step, smoothly ramped figure-8 (analytic vel/acc)
  metrics.py        rise/overshoot/settling, RMSE, recovery time
  experiments.py    every number in this README
  render.py         offscreen GIFs: figure-8 with gust arrow; side-by-side rotor-failure comparisons (round 1, round 1 vs 2)
  fault.py          rotor-failure detector, relaxed-hover trim, spin-scheduled reduced-attitude LQR, FT wrapper
  fault_experiments.py  pillar slalom (optional failure-aware heading), failure sweeps (clutter / wind / low altitude /
                    clearance / ablation; round 2: heading, replanning, ESKF), parallel sweep runner
  replan.py         post-failure emergency planner: landing-spot candidates, quintic reduced-agility references,
                    rollouts on a pillar-free MuJoCo twin; replanning fault-tolerant controller
  assets/skydio_x2/ vendored from MuJoCo Menagerie (Apache-2.0, see its LICENSE)
tests/              33 pytest tests (model, linearisation, controllers, estimator, metrics, rotor failure, replanning)
```

## Honest limitations
- **Simulation only.** There is no rotor aerodynamics beyond MuJoCo's inertia-box drag: no blade flapping, ground effect or motor saturation dynamics. Sensor noise is white Gaussian plus a constant bias.
- **Tuning:** gains were hand-tuned on the nominal figure-8 and step until PID and LQR had comparable RMSE. No automatic tuning, and no claim that either is optimal.
- **MPC model:** the MPC uses a single linearisation at hover, so it would degrade on aggressive (>35° tilt) manoeuvres. No rotor saturated in any test here, so the constraints were never active.
- **Timing:** measured in Python on a heavily loaded laptop. This isn't an embedded real-time benchmark.

## Next steps
- Nonlinear MPC (acados / CasADi), or iLQR linearised along the trajectory for aggressive flight.
- Geometric SE(3) tracking controller (Lee et al.) as a fourth baseline. INDI for disturbance rejection, and incremental NDI (Sun et al.) as an alternative rotor-failure controller to compare with the LQR.
- Rotor failure: make the emergency planner real-time (precomputed drift-primitive library or C++ rollouts), plan with a model that differs from the plant, and identify the yaw-damping coefficient from data instead of assuming it.
- Fuse the mass estimate and the gust (external-force) estimate into the ESKF as extra states.
- Rotor drag and ground effect in the plant. Sensor delays. Wind fields with Dryden turbulence.
- Port the rate loop to C++ and run software-in-the-loop against PX4.

## License
MIT for this code (see [LICENSE](LICENSE)). The Skydio X2 model is from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and is distributed under its own Apache-2.0 license.
