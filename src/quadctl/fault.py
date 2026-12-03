"""Single-rotor failure: detection and a fault-tolerant "relaxed hover" controller.

When one rotor of a quadrotor dies, the remaining three cannot produce zero yaw
torque *and* zero roll/pitch torque *and* lift at the same time.  The classic way
out (Mueller & D'Andrea, ICRA 2014, "Stability and control of a quadrocopter
despite the complete loss of one, two, or three propellers") is to give up yaw:
the vehicle is allowed to spin about a body-fixed *primary axis* ``n`` at a constant
rate, and only the direction of ``n`` in the world (the reduced attitude) is
controlled.  The time-averaged thrust then points along ``n``, so steering ``n``
steers the vehicle, exactly like tilting a normal quad.

This module implements

* :func:`relaxed_hover_trim` - the spinning equilibrium ("relaxed hover") of the
  actual X2 model, solved numerically from the rigid-body equations with the
  model's own allocation matrix and inertia (incl. the product of inertia),
* :class:`RelaxedHoverController` - an LQR on the reduced-attitude dynamics
  linearised about that equilibrium (body rates, the two tilt components of the
  desired direction expressed in the body frame, and the three rotor thrust
  states), with a world-frame position loop on top,
* :class:`RotorFaultDetector` - a model-based residual: measured angular
  acceleration (differentiated gyro) minus the angular acceleration predicted
  from the commanded thrusts.  A rotor loss produces a residual along a known
  per-rotor signature, which both detects and isolates the failed rotor,
* :class:`FaultTolerantController` - nominal controller + detector, switching to
  the relaxed-hover controller for the isolated rotor.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy.linalg import expm, solve_discrete_are
from scipy.optimize import least_squares

from quadctl.controllers.base import Controller
from quadctl.rotations import Array
from quadctl.sim import QuadParams, State
from quadctl.trajectory import Reference, Trajectory

DEFAULT_YAW_DAMPING = 0.015  # [N m s/rad] used for every fault experiment (see sim.build_model)


def _v(*x: float) -> Array:
    return np.array(x, dtype=np.float64)


def opposite(rotor: int) -> int:
    return (rotor + 2) % 4


# --------------------------------------------------------------------------- equilibrium
@dataclass(frozen=True)
class RelaxedHoverTrim:
    failed: int
    n_body: Array  # unit primary axis in the body frame
    spin: float  # angular speed about n [rad/s] (signed)
    thrust: Array  # 4 rotor thrusts [N], failed one = 0

    @property
    def omega(self) -> Array:
        return self.spin * self.n_body

    @property
    def tilt_deg(self) -> float:
        """Angle between the primary axis and body z (how 'tilted' the airframe flies)."""
        return float(np.degrees(np.arccos(np.clip(self.n_body[2], -1.0, 1.0))))


def _body_rate_dot(p: QuadParams, yaw_damping: float, omega: Array, f: Array) -> Array:
    j = p.inertia
    tau = p.alloc[1:] @ f - np.array([0.0, 0.0, yaw_damping * omega[2]]) - np.cross(omega, j @ omega)
    out: Array = np.linalg.solve(j, tau)
    return out


RateDynamics = Callable[[Array, Array], Array]  # (body rates, 4 rotor thrusts) -> body angular acceleration


def analytic_rate_dynamics(p: QuadParams, yaw_damping: float) -> RateDynamics:
    """Rigid body + rotor torques + linear yaw damping (no fluid drag)."""
    return lambda omega, f: _body_rate_dot(p, yaw_damping, omega, f)


def mujoco_rate_dynamics(model: mujoco.MjModel) -> RateDynamics:
    """Angular acceleration straight from ``mj_forward`` (includes MuJoCo's fluid drag and joint damping).

    Same philosophy as the LQR, which linearises MuJoCo itself: the trim and the
    linear model then describe what the simulator actually does.
    """
    data = mujoco.MjData(model)
    bid = model.body("x2").id

    def f(omega: Array, thrust: Array) -> Array:
        data.qpos[:] = 0.0
        data.qpos[:7] = [0.0, 0.0, 50.0, 1.0, 0.0, 0.0, 0.0]  # far above floor/obstacles: no contacts
        data.qvel[:] = 0.0
        data.qvel[3:6] = omega
        data.act[:] = thrust
        data.ctrl[:] = thrust
        data.xfrc_applied[bid] = 0.0
        mujoco.mj_forward(model, data)
        out: Array = data.qacc[3:6].copy()
        return out

    return f


def relaxed_hover_trim(
    p: QuadParams,
    failed: int,
    yaw_damping: float = DEFAULT_YAW_DAMPING,
    rho: float = 0.3,
    dyn: RateDynamics | None = None,
) -> RelaxedHoverTrim:
    """Solve for the spinning hover equilibrium with rotor ``failed`` dead.

    Unknowns: primary axis tilt (n_x, n_y), spin rate, three rotor thrusts.  Equations:
    body-frame torque balance (rotor torques = gyroscopic term + yaw drag), average
    lift along n equals weight, and two design choices - the rotor opposite the failed
    one carries ``rho`` times the mean of its two neighbours, and the neighbours share
    equally (Mueller & D'Andrea use the same ratio parameter).
    """
    alive = [i for i in range(4) if i != failed]
    opp = opposite(failed)
    nb = [i for i in alive if i != opp]
    rate_dot = dyn or analytic_rate_dynamics(p, yaw_damping)

    def unpack(x: Array) -> tuple[Array, float, Array]:
        nx, ny, w = x[:3]
        nz = np.sqrt(max(1.0 - nx * nx - ny * ny, 1e-9))
        f = np.zeros(4)
        f[alive] = x[3:]
        return np.array([nx, ny, nz]), float(w), f

    def residual(x: Array) -> Array:
        n, w, f = unpack(x)
        om = w * n
        bal = p.inertia @ rate_dot(om, f)
        return np.concatenate(
            [bal, [f.sum() * n[2] - p.mass * p.g, f[opp] - rho * 0.5 * (f[nb[0]] + f[nb[1]]), f[nb[0]] - f[nb[1]]]]
        )

    yaw_sign = float(np.sign(p.alloc[3, alive].sum()))
    f0 = p.mass * p.g / 3.0
    w0 = yaw_sign * abs(p.alloc[3, 0]) * f0 / max(yaw_damping, 1e-4)
    sol = least_squares(residual, np.array([0.0, 0.0, w0, f0, f0, f0]), xtol=1e-12, ftol=1e-12)
    if np.max(np.abs(sol.fun)) > 1e-6:
        raise RuntimeError(f"relaxed-hover trim did not converge (residual {np.max(np.abs(sol.fun)):.2e})")
    n, w, f = unpack(sol.x)
    return RelaxedHoverTrim(failed=failed, n_body=n, spin=w, thrust=f)


# --------------------------------------------------------------------------- controller
def project_collective(u: Array, total: float, lo: float, hi: float, iters: int = 40) -> Array:
    """Closest thrusts to ``u`` within [lo, hi] whose sum is ``total``: clip(u - lam) with lam found by bisection.

    Plain clipping of a negative command to 0 silently *adds* collective thrust, which
    after a rotor failure (the opposite rotor sits near 0 N) makes the vehicle climb
    and accelerate sideways; this keeps the collective the position loop asked for.
    """
    total = float(np.clip(total, lo * len(u), hi * len(u)))
    a, b = float(np.min(u) - hi), float(np.max(u) - lo)
    for _ in range(iters):
        lam = 0.5 * (a + b)
        if np.clip(u - lam, lo, hi).sum() > total:
            a = lam
        else:
            b = lam
    out: Array = np.clip(u - 0.5 * (a + b), lo, hi)
    return out


@dataclass
class RelaxedHoverGains:
    kp_pos: Array = field(default_factory=lambda: _v(3.5, 3.5, 5.0))
    kd_pos: Array = field(default_factory=lambda: _v(3.5, 3.5, 4.0))
    ki_pos: Array = field(default_factory=lambda: _v(0.3, 0.3, 1.0))
    i_limit: float = 1.5  # [m/s^2]
    i_err_clip: float = 0.2  # [m]
    max_tilt_deg: float = 45.0
    q_rate: Array = field(default_factory=lambda: _v(0.02, 0.02, 0.0))
    q_dir: float = 20.0
    q_act: float = 0.0
    r_input: float = 0.02
    spinup_boost: float = 0.0  # extra collective while the spin is below trim: kappa *= 1 + boost * (1 - spin/trim)
    thrust_projection: float = 0.0  # exponent k: collective *= max(cos(angle(n, d)), 0.3)^k  (0 = off)


class RelaxedHoverController:
    """Reduced-attitude LQR about the relaxed-hover equilibrium + position loop (yaw is uncontrolled).

    Linear model (continuous, body frame), state ``x = [w(3), h_x, h_y, f_alive(3)]``:

        J w_dot = M f - c_yaw w_z e_z - w x J w,    h_dot = h x w,    f_dot = (u - f) / tau_m

    where ``h = R^T d`` is the desired thrust direction ``d`` (world) seen from the body.
    At the equilibrium ``h = n`` and ``w = spin * n``.  The input is restricted to the
    2-D subspace that leaves the collective thrust unchanged; the collective itself is
    set by the position loop.

    Gain scheduling on the spin rate: right after a failure the airframe is not yet
    spinning, and the gyroscopic coupling that the equilibrium relies on is absent.
    The model is therefore linearised at several fractions of the trim spin rate
    (same trim thrusts) and the gain matching the measured spin is used.
    """

    name = "RelaxedHover"

    def __init__(
        self,
        params: QuadParams,
        dt: float,
        failed: int,
        yaw_damping: float = DEFAULT_YAW_DAMPING,
        motor_tau: float = 0.02,
        gains: RelaxedHoverGains | None = None,
        rho: float = 0.3,
        dyn: RateDynamics | None = None,
        schedule: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25),
    ) -> None:
        self.p = params
        self.dt = dt
        self.failed = failed
        self.tau_m = motor_tau
        self.g = gains or RelaxedHoverGains()
        self.dyn = dyn or analytic_rate_dynamics(params, yaw_damping)
        self.trim = relaxed_hover_trim(params, failed, yaw_damping, rho, self.dyn)
        self.alive = [i for i in range(4) if i != failed]
        ones = np.ones((1, 3)) / np.sqrt(3.0)
        _, _, vt = np.linalg.svd(ones)
        self.null = vt[1:].T  # 3x2 basis with column sums zero
        q = np.diag(np.concatenate([self.g.q_rate, [self.g.q_dir, self.g.q_dir], np.full(3, self.g.q_act)]))
        r = self.g.r_input * np.eye(2)
        self.schedule = np.asarray(schedule, dtype=np.float64)
        self.gains_k: list[Array] = []
        for frac in self.schedule:
            a, b = self.linearize(frac)
            ad, bd = self._discretize(a, b @ self.null)
            pmat = solve_discrete_are(ad, bd, q, r)
            self.gains_k.append(np.linalg.solve(r + bd.T @ pmat @ bd, bd.T @ pmat @ ad))
            if frac == 1.0:
                self.a_lin, self.b_lin = a, b
                self.closed_loop = ad - bd @ self.gains_k[-1]
        self.reset()

    # -- model ---------------------------------------------------------------
    def _f(self, x: Array, u: Array) -> Array:
        om, hxy, fa = x[:3], x[3:5], x[5:8]
        hz = float(np.sqrt(max(1.0 - float(hxy @ hxy), 1e-9)))
        h = np.array([hxy[0], hxy[1], hz])
        f = np.zeros(4)
        f[self.alive] = fa
        w_dot = self.dyn(om, f)
        h_dot = np.cross(h, om)
        f_dot = (u - fa) / self.tau_m
        return np.concatenate([w_dot, h_dot[:2], f_dot])

    def operating_point(self, spin_frac: float = 1.0) -> tuple[Array, Array]:
        tr = self.trim
        x0 = np.concatenate([spin_frac * tr.omega, tr.n_body[:2], tr.thrust[self.alive]])
        return x0, tr.thrust[self.alive].copy()

    def linearize(self, spin_frac: float = 1.0, eps: float = 1e-6) -> tuple[Array, Array]:
        x0, u0 = self.operating_point(spin_frac)
        a = np.zeros((8, 8))
        b = np.zeros((8, 3))
        for i in range(8):
            d = np.zeros(8)
            d[i] = eps
            a[:, i] = (self._f(x0 + d, u0) - self._f(x0 - d, u0)) / (2 * eps)
        for i in range(3):
            d = np.zeros(3)
            d[i] = eps
            b[:, i] = (self._f(x0, u0 + d) - self._f(x0, u0 - d)) / (2 * eps)
        return a, b

    def _discretize(self, a: Array, b: Array) -> tuple[Array, Array]:
        n, m = b.shape
        big = np.zeros((n + m, n + m))
        big[:n, :n] = a
        big[:n, n:] = b
        e = expm(big * self.dt)
        return e[:n, :n], e[:n, n:]

    def gain(self, spin_frac: float) -> Array:
        """Linearly interpolated LQR gain for the measured spin (fraction of the trim spin)."""
        s = float(np.clip(spin_frac, self.schedule[0], self.schedule[-1]))
        j = int(np.clip(np.searchsorted(self.schedule, s) - 1, 0, len(self.schedule) - 2))
        w = (s - self.schedule[j]) / (self.schedule[j + 1] - self.schedule[j])
        out: Array = (1.0 - w) * self.gains_k[j] + w * self.gains_k[j + 1]
        return out

    # -- runtime -------------------------------------------------------------
    def reset(self) -> None:
        self.i_pos = np.zeros(3)
        self.f_est = self.trim.thrust[self.alive].copy()

    def init_from(self, f_est_all: Array, i_pos: Array | None = None) -> None:
        """Bumpless hand-over: start the motor model from the thrusts the previous controller commanded and,
        if given, the position integrator from the nominal controller's (it already holds e.g. the wind offset)."""
        self.f_est = np.asarray(f_est_all, dtype=np.float64)[self.alive].copy()
        if i_pos is not None:
            self.i_pos = np.clip(np.asarray(i_pos, dtype=np.float64), -self.g.i_limit, self.g.i_limit)

    def __call__(self, t: float, state: State, ref: Reference, traj: Trajectory | None = None) -> Array:
        g, p, tr = self.g, self.p, self.trim
        # ---- position loop -> desired average thrust vector -------------------
        e_p = ref.pos - state.pos
        e_v = ref.vel - state.vel
        self.i_pos = np.clip(self.i_pos + g.ki_pos * np.clip(e_p, -g.i_err_clip, g.i_err_clip) * self.dt, -g.i_limit, g.i_limit)
        a_cmd = ref.acc + g.kp_pos * e_p + g.kd_pos * e_v + self.i_pos
        a_cmd[2] = float(np.clip(a_cmd[2], -0.6 * p.g, 0.8 * p.g))
        a_xy_max = np.tan(np.radians(g.max_tilt_deg)) * (p.g + a_cmd[2])
        nrm = float(np.linalg.norm(a_cmd[:2]))
        if nrm > a_xy_max:
            a_cmd[:2] *= a_xy_max / nrm
        f_world = p.mass * (a_cmd + np.array([0.0, 0.0, p.g]))
        d = f_world / np.linalg.norm(f_world)
        kappa = float(np.linalg.norm(f_world) / (tr.thrust.sum() * tr.n_body[2]))
        # ---- reduced-attitude LQR, scheduled on the measured spin -------------
        h = state.rot.T @ d
        if g.thrust_projection > 0:
            kappa *= max(float(h @ tr.n_body), 0.3) ** g.thrust_projection
        frac = float(state.omega @ tr.n_body) / tr.spin
        frac_c = float(np.clip(frac, 0.0, self.schedule[-1]))
        if g.spinup_boost > 0:
            kappa *= 1.0 + g.spinup_boost * max(0.0, 1.0 - frac_c)
        _, u0 = self.operating_point()
        dx = np.concatenate([state.omega - frac_c * tr.omega, h[:2] - tr.n_body[:2], self.f_est - kappa * u0])
        v = -self.gain(frac) @ dx
        u_alive = project_collective(kappa * u0 + self.null @ v, kappa * float(u0.sum()), p.f_min, p.f_max)
        self.f_est += (u_alive - self.f_est) * (1.0 - np.exp(-self.dt / self.tau_m))
        u = np.zeros(4)
        u[self.alive] = u_alive
        return u


# --------------------------------------------------------------------------- detection
@dataclass
class DetectorConfig:
    lp_tau: float = 0.01  # [s] low-pass on the angular-acceleration residual
    loss_frac: float = 0.5  # declare a fault when the estimated thrust loss exceeds this fraction ...
    min_loss: float = 1.0  # ... and this many newtons
    persist: int = 4  # consecutive samples above threshold
    gyro_std: float = 0.0  # [rad/s] white gyro noise added inside the detector (0 = ideal gyro)
    seed: int = 0


class RotorFaultDetector:
    """Residual between measured and predicted angular acceleration.

    The model predicts ``alpha = J^-1 (M f_hat - c w_z e_z - w x J w)`` from the
    commanded thrusts passed through the known motor lag.  A dead rotor ``i`` turns
    the measured-minus-predicted residual into ``-J^-1 M[:, i] * f_i``, so projecting
    the residual on each rotor's signature gives a thrust-loss estimate per rotor; the
    rotor whose estimate best explains the residual is reported once its loss exceeds
    the threshold for ``persist`` consecutive samples.
    """

    def __init__(
        self, params: QuadParams, dt: float, yaw_damping: float = 0.0, motor_tau: float = 0.02, cfg: DetectorConfig | None = None
    ) -> None:
        self.p = params
        self.dt = dt
        self.c_yaw = yaw_damping
        self.cfg = cfg or DetectorConfig()
        self.a_m = 1.0 - np.exp(-dt / motor_tau)
        self.a_lp = 1.0 - np.exp(-dt / self.cfg.lp_tau)
        self.sig = np.linalg.solve(params.inertia, params.alloc[1:])  # 3x4: alpha per newton of rotor i
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.cfg.seed)
        self.f_hat = np.full(4, self.p.hover_thrust)
        self.prev_w: Array | None = None
        self.prev_pred = np.zeros(3)
        self.res = np.zeros(3)
        self.loss = np.zeros(4)
        self.count = 0
        self.detected: int | None = None
        self.t_detect: float | None = None

    def update(self, t: float, omega_meas: Array, u_cmd: Array) -> int | None:
        """Feed one gyro sample and the rotor command about to be applied; return the failed rotor once detected."""
        w = np.asarray(omega_meas, dtype=np.float64)
        if self.cfg.gyro_std > 0:
            w = w + self.rng.normal(0.0, self.cfg.gyro_std, 3)
        if self.prev_w is not None:
            alpha_meas = (w - self.prev_w) / self.dt
            self.res += self.a_lp * ((alpha_meas - self.prev_pred) - self.res)
            # least-squares thrust loss per rotor: res ~ -sig_i * loss_i
            s = self.sig
            self.loss = -(s.T @ self.res) / np.sum(s * s, axis=0)
            fit_err = np.linalg.norm(self.res[:, None] + s * self.loss[None, :], axis=0)
            best = int(np.argmin(fit_err - 1e-9 * self.loss))
            thr = max(self.cfg.min_loss, self.cfg.loss_frac * self.f_hat[best])
            if self.detected is None:
                ok = self.loss[best] > thr and fit_err[best] < 0.5 * np.linalg.norm(self.res)
                self.count = self.count + 1 if ok else 0
                if self.count >= self.cfg.persist:
                    self.detected, self.t_detect = best, t
        self.prev_w = w
        # prediction for the next interval uses the thrust state at the start of the step
        f_now = self.f_hat.copy()
        self.prev_pred = _body_rate_dot(self.p, self.c_yaw, w, f_now)
        self.f_hat += self.a_m * (np.clip(u_cmd, self.p.f_min, self.p.f_max) - self.f_hat)
        return self.detected


class FaultTolerantController:
    """Nominal controller until the detector isolates a dead rotor, then relaxed hover for that rotor."""

    def __init__(
        self,
        nominal: Controller,
        params: QuadParams,
        dt: float,
        yaw_damping: float = DEFAULT_YAW_DAMPING,
        detector_cfg: DetectorConfig | None = None,
        dyn: RateDynamics | None = None,
        gains: RelaxedHoverGains | None = None,
        handover_integrator: bool = True,
    ) -> None:
        self.nominal = nominal
        self.handover_integrator = handover_integrator
        self.name = f"FT({nominal.name})"
        self.p = params
        self.dt = dt
        self.c_yaw = yaw_damping
        self.detector = RotorFaultDetector(params, dt, yaw_damping, cfg=detector_cfg)
        self.recovery = {i: RelaxedHoverController(params, dt, i, yaw_damping, gains=gains, dyn=dyn) for i in range(4)}
        self.reset()

    def reset(self) -> None:
        self.nominal.reset()
        self.detector.reset()
        for c in self.recovery.values():
            c.reset()
        self.active: RelaxedHoverController | None = None
        self._last_u = np.full(4, self.p.hover_thrust)

    @property
    def t_detect(self) -> float | None:
        return self.detector.t_detect

    def __call__(self, t: float, state: State, ref: Reference, traj: Trajectory | None = None) -> Array:
        if self.active is None:
            u = self.nominal(t, state, ref, traj)
            failed = self.detector.update(t, state.omega, u)
            if failed is not None:
                self.active = self.recovery[failed]
                self.active.reset()
                i_nom = getattr(self.nominal, "i_pos", None) if self.handover_integrator else None
                self.active.init_from(self.detector.f_hat, i_nom)
                u = self.active(t, state, ref, traj)
            self._last_u = u
            return u
        u = self.active(t, state, ref, traj)
        self._last_u = u
        return u
