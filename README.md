# quadctl: quadcopter flight control in MuJoCo (PID vs LQR vs MPC)

**A Skydio X2 quadrotor in MuJoCo, flown by three controllers I wrote from scratch: cascaded PID, LQR with integral action, and a linear MPC with preview and rotor-limit constraints. Each one is fed by an error-state EKF and tested against gusts, payload changes and mass errors.**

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

pytest -q                                   # 17 tests, ~5-15 s
python -m quadctl.experiments               # all experiments -> results/metrics.json + media/*.png (~10 min)
python -m quadctl.experiments --only step figure8   # a subset
python -m quadctl.render --controller MPC   # media/figure8.gif (PID / LQR also available)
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
  sim.py            MuJoCo wrapper: model build (MjSpec motor lag), params/allocation from XML, gusts, mass scaling
  linearize.py      mjd_transitionFD and hand-derived hover models, ZOH lift
  mixer.py          allocation inverse with saturation priority
  controllers/      pid.py, lqr.py, mpc.py
  estimation.py     sensor noise models, ESKF, complementary-filter baseline
  adaptation.py     accelerometer-based mass / hover-thrust estimator
  trajectory.py     hover, step, smoothly ramped figure-8 (analytic vel/acc)
  metrics.py        rise/overshoot/settling, RMSE, recovery time
  experiments.py    every number in this README
  render.py         offscreen GIF with trail, reference and gust arrow
  assets/skydio_x2/ vendored from MuJoCo Menagerie (Apache-2.0, see its LICENSE)
tests/              17 pytest tests (model, linearisation, controllers, estimator, metrics)
```

## Honest limitations
- **Simulation only.** There is no rotor aerodynamics beyond MuJoCo's inertia-box drag: no blade flapping, ground effect or motor saturation dynamics. Sensor noise is white Gaussian plus a constant bias.
- **Tuning:** gains were hand-tuned on the nominal figure-8 and step until PID and LQR had comparable RMSE. No automatic tuning, and no claim that either is optimal.
- **MPC model:** the MPC uses a single linearisation at hover, so it would degrade on aggressive (>35° tilt) manoeuvres. No rotor saturated in any test here, so the constraints were never active.
- **Timing:** measured in Python on a heavily loaded laptop. This isn't an embedded real-time benchmark.

## Next steps
- Nonlinear MPC (acados / CasADi), or iLQR linearised along the trajectory for aggressive flight.
- Geometric SE(3) tracking controller (Lee et al.) as a fourth baseline. INDI for disturbance rejection.
- Fuse the mass estimate and the gust (external-force) estimate into the ESKF as extra states.
- Rotor drag and ground effect in the plant. Sensor delays. Wind fields with Dryden turbulence.
- Port the rate loop to C++ and run software-in-the-loop against PX4.

## License
MIT for this code (see [LICENSE](LICENSE)). The Skydio X2 model is from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and is distributed under its own Apache-2.0 license.
