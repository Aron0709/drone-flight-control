"""Post-failure replanning: escape the obstacles and pick an emergency landing spot for the spinning vehicle.

After a rotor dies, the relaxed-hover controller needs about a second of spin-up
before it can hold its thrust axis.  During that time the vehicle drifts up to
~1.5 m, and in the pillar slalom that drift is what kills it (every strike of the
first-round fault-tolerant controller happened 0.75-0.96 s after the failure while
it tried to re-join the original path).

The planner here runs once, when the detector isolates the rotor:

1. **Candidates.** Emergency landing spots on rings around the vehicle's stopping
   point (plus the stopping point itself), at the cruise altitude.  Spots whose rotor
   tips would be closer than ``spot_clearance`` to a pillar are discarded.
2. **Reduced-agility reference.** For each spot a reference that (a) brakes the
   current velocity for ``latency`` seconds (the time the plan takes to compute),
   then (b) flies a quintic to the spot with a lower speed / acceleration limit than
   the nominal flight, (c) hovers, and (d) descends slowly.  References that pass
   closer than ``path_clearance`` to a pillar are discarded.
3. **Rollout check.** Each remaining reference is flown for ``horizon`` seconds on a
   pillar-free *copy* of the MuJoCo model (a "digital twin", without wind) by a copy
   of the relaxed-hover controller, starting from the (estimated) state at detection.
   This predicts the spin-up drift for *that* command, which a purely geometric
   planner cannot know.  The score of a candidate is the smaller of the predicted
   rotor-tip clearance during the rollout and the geometric clearance of the rest of
   its reference minus a tracking allowance (a large rollout tilt also lowers the score, see
   ``PlannerConfig.tilt_cap_deg``).  The highest score wins.  Rollouts are
   pruned as soon as they fall below the best score found so far.

The twin uses the same model the controllers are designed on (the LQR also
linearises MuJoCo), so the prediction is optimistic about model error; it does not
know the wind.  The compute time per plan is measured and reported.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from quadctl.controllers.base import Controller
from quadctl.fault import DEFAULT_YAW_DAMPING, DetectorConfig, FaultTolerantController, RelaxedHoverController, RelaxedHoverGains
from quadctl.rotations import Array
from quadctl.sim import Pillar, QuadParams, QuadSim, State
from quadctl.trajectory import Reference, Trajectory

DRONE_RADIUS = 0.36  # rotor tip distance from the CoM [m] (arm 0.23 m + rotor radius 0.13 m)


def tip_clearance(xy: Array, pillars: Sequence[Pillar]) -> Array:
    """Rotor-tip clearance to the nearest pillar surface for each row of ``xy`` (N x 2) [m]; inf without pillars."""
    pts = np.atleast_2d(np.asarray(xy, dtype=np.float64))[:, :2]
    if not pillars:
        return np.full(len(pts), np.inf, dtype=np.float64)
    c = np.array([[p.x, p.y] for p in pillars], dtype=np.float64)
    r = np.array([p.radius for p in pillars], dtype=np.float64)
    d = np.linalg.norm(pts[:, None, :] - c[None, :, :], axis=2) - r[None, :]
    out: Array = d.min(axis=1) - DRONE_RADIUS
    return out


# --------------------------------------------------------------------------- reference
def quintic(p0: Array, v0: Array, a0: Array, p1: Array, duration: float) -> Array:
    """Coefficients (6 x dim, ascending powers) of the quintic from (p0, v0, a0) to (p1, 0, 0) in ``duration``."""
    tt = duration
    c0, c1, c2 = p0, v0, 0.5 * a0
    d = p1 - (c0 + c1 * tt + c2 * tt**2)
    dv = -(c1 + 2 * c2 * tt)
    da = -(2 * c2)
    m = np.array([[tt**3, tt**4, tt**5], [3 * tt**2, 4 * tt**3, 5 * tt**4], [6 * tt, 12 * tt**2, 20 * tt**3]], dtype=np.float64)
    hi = np.linalg.solve(m, np.vstack([d, dv, da]))
    out: Array = np.vstack([c0, c1, c2, hi])
    return out


def eval_poly(c: Array, s: float) -> tuple[Array, Array, Array]:
    s = float(s)
    pw = np.array([1.0, s, s**2, s**3, s**4, s**5])
    dp = np.array([0.0, 1.0, 2 * s, 3 * s**2, 4 * s**3, 5 * s**4])
    ddp = np.array([0.0, 0.0, 2.0, 6 * s, 12 * s**2, 20 * s**3])
    return pw @ c, dp @ c, ddp @ c


def fit_duration(p0: Array, v0: Array, a0: Array, p1: Array, v_max: float, a_max: float) -> float:
    """Shortest duration (0.25 s grid) for which the quintic stays within the speed / acceleration limits."""
    v_lim = max(v_max, float(np.linalg.norm(v0)) * 1.05)
    a_lim = max(a_max, float(np.linalg.norm(a0)) * 1.05)
    for tt in np.arange(0.5, 20.0, 0.25):
        c = quintic(p0, v0, a0, p1, float(tt))
        ss = np.linspace(0.0, tt, 25)
        v = np.array([eval_poly(c, s)[1] for s in ss])
        a = np.array([eval_poly(c, s)[2] for s in ss])
        if np.linalg.norm(v, axis=1).max() <= v_lim and np.linalg.norm(a, axis=1).max() <= a_lim:
            return float(tt)
    return 20.0


@dataclass
class EmergencyTrajectory:
    """Brake -> quintic transfer to the landing spot -> hover -> slow vertical descent (implements ``Trajectory``)."""

    t0: float
    p0: Array
    v0: Array
    target: Array  # landing spot at cruise altitude
    latency: float = 0.1
    brake_decel: float = 2.0
    v_max: float = 0.6
    a_max: float = 1.0
    hover_s: float = 1.5
    land_rate: float = 0.4

    def __post_init__(self) -> None:
        z3 = np.zeros(3, dtype=np.float64)
        v0 = np.asarray(self.v0, dtype=np.float64).copy()
        v0[2] = 0.0
        sp = float(np.linalg.norm(v0))
        self.stop = self.p0 + (v0 * sp / (2.0 * self.brake_decel) if sp > 1e-6 else z3)
        self.t_brake = max(2.0 * sp / self.brake_decel, 0.5) if sp > 1e-6 else 0.5
        self.c_brake = quintic(self.p0, v0, z3, self.stop, self.t_brake)
        lat = min(self.latency, self.t_brake)
        pb, vb, ab = eval_poly(self.c_brake, lat)
        self.t_switch = self.t0 + lat
        self.t_move = fit_duration(pb, vb, ab, self.target, self.v_max, self.a_max)
        self.c_move = quintic(pb, vb, ab, self.target, self.t_move)
        self.t_land = self.t_switch + self.t_move + self.hover_s

    def __call__(self, t: float) -> Reference:
        z3 = np.zeros(3, dtype=np.float64)
        if t < self.t_switch:
            p, v, a = eval_poly(self.c_brake, max(t - self.t0, 0.0))
            return Reference(p, v, a)
        s = t - self.t_switch
        if s < self.t_move:
            p, v, a = eval_poly(self.c_move, s)
            return Reference(p, v, a)
        pos = self.target.copy()
        if t <= self.t_land:
            return Reference(pos, z3, z3.copy())
        pos[2] -= self.land_rate * (t - self.t_land)
        return Reference(pos, np.array([0.0, 0.0, -self.land_rate]), z3)

    def sample_xy(self, t_from: float, dt: float = 0.05) -> Array:
        ts = np.arange(t_from, self.t_land + 1e-9, dt)
        return np.array([self(float(t)).pos[:2] for t in ts], dtype=np.float64).reshape(-1, 2)


# --------------------------------------------------------------------------- planner
@dataclass
class PlannerConfig:
    radii: tuple[float, ...] = (0.0, 0.6, 1.2, 1.8, 2.4, 3.0)
    n_dirs: int = 16
    horizon: float = 1.6  # rollout length [s]: covers the spin-up transient where all strikes happened
    latency: float = 0.1  # [s] keep braking this long before the planned reference starts
    spot_clearance: float = 0.6  # min rotor-tip clearance of a landing spot [m]
    path_clearance: float = 0.3  # min rotor-tip clearance of the reference after the rollout horizon [m]
    track_margin: float = 0.15  # tracking allowance subtracted from the reference clearance after the horizon [m]
    # reduced-agility profiles for the degraded vehicle: (brake deceleration [m/s^2], max accel [m/s^2], max speed [m/s]).
    # Every landing spot is tried with each profile; the nominal flight uses up to ~2 m/s^2 and 1 m/s.
    profiles: tuple[tuple[float, float, float], ...] = ((2.0, 1.0, 0.6), (2.0, 2.0, 1.0), (3.0, 1.0, 0.6))
    hover_s: float = 1.5
    land_rate: float = 0.4
    bounds: tuple[float, float, float, float] = (-6.0, 6.0, -4.0, 4.0)  # flyable area x_min, x_max, y_min, y_max
    rollout_every: int = 2  # evaluate the clearance every n twin steps
    # near-flips count as a risk too: a rollout whose tilt peaks at ``tilt_cap`` deg scores 0 m, and every degree
    # below the cap is worth ``tilt_weight`` m of clearance (so 60 deg ~ 0.45 m).  Without this the planner picked
    # a 2 m retreat that the twin flew through a 77 deg near-flip and a 5 m excursion.
    tilt_cap_deg: float = 75.0
    tilt_weight: float = 0.03


@dataclass
class PlanInfo:
    candidates: int = 0
    rollouts: int = 0
    rollout_steps: int = 0
    wall_ms: float = 0.0
    score: float = float("nan")
    predicted_clearance: float = float("nan")  # rollout min clearance of the chosen plan (capped by the tilt-risk term)
    target: Array = field(default_factory=lambda: np.zeros(3, dtype=np.float64))


class EmergencyPlanner:
    def __init__(
        self, pillars: Sequence[Pillar], yaw_damping: float = DEFAULT_YAW_DAMPING, cfg: PlannerConfig | None = None
    ) -> None:
        self.pillars = tuple(pillars)
        self.cfg = cfg or PlannerConfig()
        self.twin = QuadSim(yaw_damping=yaw_damping)  # pillar-free copy of the plant model, no wind

    def candidates(self, t0: float, p0: Array, v0: Array, z: float) -> list[EmergencyTrajectory]:
        """Reference to every admissible landing spot around the braking point, once per agility profile."""
        cfg = self.cfg
        out: list[EmergencyTrajectory] = []
        b0, a0, vm0 = cfg.profiles[0]
        centre = EmergencyTrajectory(t0, p0, v0, p0, cfg.latency, b0, vm0, a0).stop
        for r in cfg.radii:
            dirs = [0.0] if r == 0.0 else list(np.linspace(0.0, 2 * np.pi, cfg.n_dirs, endpoint=False))
            for th in dirs:
                tgt = np.array([centre[0] + r * np.cos(th), centre[1] + r * np.sin(th), z], dtype=np.float64)
                x0, x1, y0, y1 = cfg.bounds
                if not (x0 <= tgt[0] <= x1 and y0 <= tgt[1] <= y1):
                    continue
                if tip_clearance(tgt[:2], self.pillars)[0] < cfg.spot_clearance:
                    continue
                for brake, a_max, v_max in cfg.profiles:
                    out.append(EmergencyTrajectory(t0, p0, v0, tgt, cfg.latency, brake, v_max, a_max, cfg.hover_s, cfg.land_rate))
        return out

    def plan(
        self, t0: float, state: State, ctrl: RelaxedHoverController, z_cruise: float
    ) -> tuple[EmergencyTrajectory, PlanInfo]:
        cfg = self.cfg
        wall0 = time.perf_counter()
        info = PlanInfo()
        cands = self.candidates(t0, state.pos, state.vel, z_cruise)
        scored: list[tuple[float, EmergencyTrajectory]] = []
        for c in cands:
            post = c.sample_xy(t0 + cfg.horizon)
            static = float(tip_clearance(post, self.pillars).min()) - cfg.track_margin if len(post) else np.inf
            ref_all = float(tip_clearance(c.sample_xy(t0), self.pillars).min())
            if ref_all < cfg.path_clearance:
                continue
            scored.append((static, c))
        info.candidates = len(scored)
        # most promising first (by geometric clearance) so that pruning bites early
        scored.sort(key=lambda sc: -sc[0])
        best: EmergencyTrajectory | None = None
        best_score = -np.inf
        best_pred = float("nan")
        for static, c in scored:
            if static <= best_score:
                continue
            pred, steps = self._rollout(t0, state, ctrl, c, stop_below=best_score)
            info.rollouts += 1
            info.rollout_steps += steps
            score = min(pred, static)
            if score > best_score:
                best, best_score, best_pred = c, score, pred
        if best is None:  # nothing passed the geometric filters: brake and land where we are
            b0, a0, vm0 = cfg.profiles[0]
            best = EmergencyTrajectory(t0, state.pos, state.vel, np.array([*state.pos[:2], z_cruise]), cfg.latency, b0, vm0, a0)
        info.wall_ms = 1e3 * (time.perf_counter() - wall0)
        info.score = float(best_score)
        info.predicted_clearance = float(best_pred)
        info.target = best.target.copy()
        return best, info

    def _rollout(
        self, t0: float, state: State, ctrl: RelaxedHoverController, traj: EmergencyTrajectory, stop_below: float
    ) -> tuple[float, int]:
        """Fly ``traj`` on the twin for ``horizon`` s; return the min rotor-tip clearance (pruned below ``stop_below``)."""
        sim = self.twin
        c = copy.deepcopy(ctrl)
        d = sim.data
        sim.reset(state.pos)
        d.time = t0
        d.qpos[3:7] = state.quat
        d.qvel[:3] = state.vel
        d.qvel[3:6] = state.omega
        act = np.zeros(4, dtype=np.float64)
        act[c.alive] = c.f_est
        d.act[:] = act
        sim.fail_rotor(c.failed)
        cfg = self.cfg
        n = int(round(cfg.horizon / sim.dt))
        worst = np.inf
        st = state
        for k in range(n):
            u = c(sim.t, st, traj(sim.t))
            sim.step(u)
            st = sim.state()
            if k % cfg.rollout_every == 0:
                tilt = float(np.degrees(np.arccos(np.clip(st.rot[2, 2], -1.0, 1.0))))
                if tilt > 80.0 or st.pos[2] < 0.12:
                    return -np.inf, k + 1
                clear = float(tip_clearance(st.pos[:2], self.pillars)[0])
                worst = min(worst, clear, cfg.tilt_weight * (cfg.tilt_cap_deg - tilt))
                if worst <= stop_below:
                    return worst, k + 1
        return worst, n


class ReplanningFTController(FaultTolerantController):
    """Fault-tolerant controller that, once the rotor is isolated, flies an emergency plan instead of the original path."""

    def __init__(
        self,
        nominal: Controller,
        params: QuadParams,
        dt: float,
        planner: EmergencyPlanner,
        yaw_damping: float = DEFAULT_YAW_DAMPING,
        detector_cfg: DetectorConfig | None = None,
        gains: RelaxedHoverGains | None = None,
    ) -> None:
        self.planner = planner
        super().__init__(nominal, params, dt, yaw_damping, detector_cfg, gains=gains)
        self.name = f"FT+replan({nominal.name})"

    def reset(self) -> None:
        super().reset()
        self.plan: EmergencyTrajectory | None = None
        self.plan_info: PlanInfo | None = None
        self.ref_used: Reference | None = None

    @property
    def t_land(self) -> float | None:
        """Start of the landing descent of the emergency plan (None before a failure is detected)."""
        return None if self.plan is None else self.plan.t_land

    def __call__(self, t: float, state: State, ref: Reference, traj: Trajectory | None = None) -> Array:
        if self.active is None:
            u = self.nominal(t, state, ref, traj)
            failed = self.detector.update(t, state.omega, u)
            self.ref_used = ref
            if failed is None:
                self._last_u = u
                return u
            self.active = self.recovery[failed]
            self.active.reset()
            i_nom = getattr(self.nominal, "i_pos", None) if self.handover_integrator else None
            self.active.init_from(self.detector.f_hat, i_nom)
            self.plan, self.plan_info = self.planner.plan(t, state, self.active, float(ref.pos[2]))
        assert self.plan is not None
        r = self.plan(t)
        self.ref_used = r
        u = self.active(t, state, r, traj)
        self._last_u = u
        return u
