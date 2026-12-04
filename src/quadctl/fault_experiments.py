"""Rotor-failure experiments: fly a slalom through pillars, kill one rotor mid-flight, compare controllers.

python -m quadctl.fault_experiments            # full sweep -> results/fault_metrics.json + media/fault_*.png
python -m quadctl.fault_experiments --gif      # also render media/rotor_failure.gif (baseline vs fault-tolerant)
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from quadctl.controllers.base import Controller
from quadctl.controllers.lqr import LQRController
from quadctl.controllers.pid import CascadedPID
from quadctl.estimation import ESKF, SensorNoise
from quadctl.fault import DEFAULT_YAW_DAMPING, DetectorConfig, FaultTolerantController, RelaxedHoverGains
from quadctl.replan import EmergencyPlanner, PlannerConfig, ReplanningFTController
from quadctl.rotations import Array
from quadctl.sim import Gust, Pillar, QuadSim
from quadctl.simulate import tilt_deg
from quadctl.trajectory import Reference

CRUISE_Z = 1.5
# A "pillar forest": the path weaves between these. Along the reference the rotor tips (0.36 m radius) pass
# within 0.67 m of the nearest pillar surface.
PILLARS: tuple[Pillar, ...] = (
    Pillar(-3.0, -1.3),
    Pillar(-1.5, 2.0),
    Pillar(-1.5, -0.4),
    Pillar(0.0, 1.6),
    Pillar(0.0, -1.9),
    Pillar(1.5, 0.4),
    Pillar(1.5, -2.0),
    Pillar(3.0, 1.3),
    Pillar(-3.0, 2.6),
    Pillar(3.0, -2.6),
)
WAYPOINTS = np.array(
    [
        [-4.5, 0.0, CRUISE_Z],
        [-3.0, 0.3, CRUISE_Z],
        [-1.5, 0.8, CRUISE_Z],
        [0.0, 0.0, CRUISE_Z],
        [1.5, -0.8, CRUISE_Z],
        [3.0, -0.3, CRUISE_Z],
        [4.5, 0.0, CRUISE_Z],
    ],
    dtype=np.float64,
)
EXAMPLE_T_FAIL = 5.0  # failure time used for the example plot and the GIF
DRONE_RADIUS = 0.36  # rotor tip distance from the CoM [m] (arm 0.23 m + rotor radius 0.13 m)


@dataclass
class SlalomThenLand:
    """Cubic-spline path through the waypoints at ~``speed`` m/s, a short hover, then a slow vertical landing."""

    waypoints: Array
    speed: float = 1.0
    t0: float = 1.0  # hover before departing
    hover_end: float = 1.5
    land_rate: float = 0.4  # [m/s]
    # None: fly at yaw 0 (first round).  A number: point body x at (path heading + yaw_offset).  With +-90 deg the
    # body y axis - the direction a rotor failure drifts the X2 - lies along the path instead of across it.
    yaw_offset: float | None = None

    def __post_init__(self) -> None:
        seg = np.linalg.norm(np.diff(self.waypoints, axis=0), axis=1)
        knots = np.concatenate([[0.0], np.cumsum(seg / self.speed)])
        self.spline = CubicSpline(knots, self.waypoints, bc_type="clamped")
        self.t_path = float(knots[-1])
        self.t_land = self.t0 + self.t_path + self.hover_end

    @property
    def duration(self) -> float:
        return self.t_land + self.waypoints[-1, 2] / self.land_rate + 2.0

    def yaw(self, t: float) -> float:
        if self.yaw_offset is None:
            return 0.0
        s = float(np.clip(t - self.t0, 0.05, self.t_path - 0.05))  # clamped spline: zero velocity at the very ends
        v = np.asarray(self.spline(s, 1), dtype=np.float64)
        return float(np.arctan2(v[1], v[0]) + self.yaw_offset)

    def __call__(self, t: float) -> Reference:
        z3 = np.zeros(3)
        yaw = self.yaw(t)
        if t < self.t0:
            return Reference(self.waypoints[0].copy(), z3, z3.copy(), yaw)
        s = min(t - self.t0, self.t_path)
        pos = np.asarray(self.spline(s), dtype=np.float64)
        if t - self.t0 >= self.t_path:
            vel, acc = z3, z3.copy()
            if t > self.t_land:
                pos = pos.copy()
                pos[2] = pos[2] - self.land_rate * (t - self.t_land)
                vel = np.array([0.0, 0.0, -self.land_rate])
            return Reference(pos, vel, acc, yaw)
        return Reference(
            pos, np.asarray(self.spline(s, 1), dtype=np.float64), np.asarray(self.spline(s, 2), dtype=np.float64), yaw
        )


def make_sim(pillars: tuple[Pillar, ...] = PILLARS) -> QuadSim:
    return QuadSim(yaw_damping=DEFAULT_YAW_DAMPING, pillars=pillars)


def pillar_clearance(pos: Array, pillars: tuple[Pillar, ...]) -> float:
    """Distance from the CoM to the nearest pillar surface minus the rotor radius (< 0 means overlap)."""
    if not pillars:
        return float("inf")
    d = [np.hypot(pos[0] - p.x, pos[1] - p.y) - p.radius for p in pillars]
    return float(min(d) - DRONE_RADIUS)


def make_controller(
    kind: str,
    sim: QuadSim,
    seed: int = 0,
    gyro_std: float = 0.005,
    gains: RelaxedHoverGains | None = None,
    planner_cfg: PlannerConfig | None = None,
) -> Controller:
    """``PID`` / ``LQR`` baselines, ``FT`` (first round: detector + relaxed hover, re-joins the path) or
    ``FT+R`` (second round: the same plus post-failure replanning to an emergency landing spot)."""
    if kind == "PID":
        return CascadedPID(sim.nominal, sim.dt)
    if kind == "LQR":
        return LQRController(sim.nominal, sim.dt)
    if kind == "FT":
        cfg = DetectorConfig(gyro_std=gyro_std, seed=seed)
        return FaultTolerantController(
            CascadedPID(sim.nominal, sim.dt), sim.nominal, sim.dt, DEFAULT_YAW_DAMPING, cfg, gains=gains
        )
    if kind == "FT+R":
        cfg = DetectorConfig(gyro_std=gyro_std, seed=seed)
        planner = EmergencyPlanner(sim.pillars, DEFAULT_YAW_DAMPING, planner_cfg)
        return ReplanningFTController(
            CascadedPID(sim.nominal, sim.dt), sim.nominal, sim.dt, planner, DEFAULT_YAW_DAMPING, cfg, gains=gains
        )
    raise ValueError(kind)


@dataclass
class Scenario:
    rotor: int | None = 0
    t_fail: float = 5.0
    seed: int = 0
    wind: Array | None = None  # constant world-frame force [N]
    gust: Gust | None = None
    traj: SlalomThenLand | None = None
    start_offset_std: float = 0.03  # random initial position offset [m] (seeded)
    estimated: bool = False  # controllers and detector see ESKF-estimated state (noisy IMU + 50 Hz position fixes)
    planner: PlannerConfig | None = None  # emergency-planner settings for "FT+R" (None = defaults)


@dataclass
class FlightResult:
    log: dict[str, Array]
    outcome: str  # "landed", "crash_tilt", "crash_ground", "hit_pillar", "timeout"
    t_end: float
    t_detect: float | None
    detected_rotor: int | None
    touchdown_speed: float | None
    min_clearance: float
    max_dev_after_fail: float
    rms_dev_recovered: float | None
    max_alt_loss: float  # largest drop below the reference altitude before the landing phase [m]
    rms_track_nominal: float = float("nan")  # tracking RMS before the failure (whole flight if none) [m]
    rms_est_err: float = float("nan")  # RMS of |estimated - true position| over the flight [m] (0 with true state)
    plan_ms: float | None = None  # wall-clock time of the emergency plan (replanning controller only)
    plan_rollouts: int | None = None
    predicted_clearance: float | None = None  # rotor-tip clearance the planner predicted for the chosen plan [m]


def fly(
    kind: str,
    sc: Scenario,
    sim: QuadSim | None = None,
    on_frame: Callable[[QuadSim, float], None] | None = None,
    gains: RelaxedHoverGains | None = None,
    ctrl: Controller | None = None,
    planner_cfg: PlannerConfig | None = None,
) -> FlightResult:
    sim = sim or make_sim()
    traj = sc.traj or SlalomThenLand(WAYPOINTS)
    rng = np.random.default_rng(1000 + sc.seed)
    start = traj(0.0).pos + np.concatenate([rng.normal(0.0, sc.start_offset_std, 2), [0.0]])
    sim.reset(start, yaw=traj.yaw(0.0))
    sim.const_wind = np.zeros(3) if sc.wind is None else np.asarray(sc.wind, dtype=np.float64)
    sim.gusts = [] if sc.gust is None else [sc.gust]
    # with the estimator the detector gets the ESKF's (noisy, bias-corrected) gyro and adds no noise of its own
    ctrl = ctrl or make_controller(
        kind, sim, sc.seed, gyro_std=0.0 if sc.estimated else 0.005, gains=gains, planner_cfg=planner_cfg or sc.planner
    )
    ctrl.reset()
    est = ESKF(SensorNoise(), seed=2000 + sc.seed) if sc.estimated else None
    if est is not None:
        est.reset(sim.state())
    t_s, pos_s, ref_s, quat_s, cmd_s, est_s = [], [], [], [], [], []
    outcome = "timeout"
    touchdown: float | None = None
    t_end = traj.duration
    while sim.t < t_end - 1e-9:
        t = sim.t
        plan_land = getattr(ctrl, "t_land", None)
        if plan_land is not None:  # an emergency plan may land later than the original path
            t_end = max(traj.duration, plan_land + traj.waypoints[-1, 2] / traj.land_rate + 2.0)
        if sc.rotor is not None and t >= sc.t_fail and sc.rotor not in sim.failed_rotors:
            sim.fail_rotor(sc.rotor)
        st = sim.state()
        meas = st if est is None else est.update(sim)
        ref = traj(t)
        u = ctrl(t, meas, ref, None)
        used = getattr(ctrl, "ref_used", None) or ref  # the replanning controller may fly its own reference
        t_s.append(t)
        pos_s.append(st.pos)
        est_s.append(meas.pos)
        ref_s.append(used.pos)
        quat_s.append(st.quat)
        cmd_s.append(np.asarray(u, dtype=np.float64).copy())
        if on_frame is not None:
            on_frame(sim, t)
        sim.step(u)
        if sim.hit_obstacle():
            outcome = "hit_pillar"
            break
        if tilt_deg(st.quat) > 80.0:
            outcome = "crash_tilt"
            break
        if st.pos[2] < 0.12:
            t_land = getattr(ctrl, "t_land", None) or traj.t_land
            if t > t_land:
                outcome, touchdown = "landed", float(-st.vel[2])
            else:
                outcome = "crash_ground"
            break
    log = {
        "t": np.asarray(t_s, dtype=np.float64),
        "pos": np.asarray(pos_s, dtype=np.float64),
        "ref": np.asarray(ref_s, dtype=np.float64),
        "quat": np.asarray(quat_s, dtype=np.float64),
        "cmd": np.asarray(cmd_s, dtype=np.float64),
        "est_pos": np.asarray(est_s, dtype=np.float64),
    }
    if outcome == "landed" and touchdown is not None and touchdown > 1.0:
        outcome = "hard_landing"
    dev = np.linalg.norm(log["pos"] - log["ref"], axis=1)
    tt = log["t"]
    after = tt >= (sc.t_fail if sc.rotor is not None else 0.0)
    t_land_end = getattr(ctrl, "t_land", None) or traj.t_land
    rec = (tt >= sc.t_fail + 3.0) & (tt < t_land_end)
    fly_phase = tt < t_land_end
    clear = min(pillar_clearance(p, sim.pillars) for p in log["pos"]) if sim.pillars else float("inf")
    t_det: float | None = None
    det_rotor: int | None = None
    if isinstance(ctrl, FaultTolerantController):
        t_det = ctrl.t_detect
        det_rotor = ctrl.detector.detected
    pinfo = ctrl.plan_info if isinstance(ctrl, ReplanningFTController) else None
    nom = (tt >= traj.t0) & (tt < min(sc.t_fail if sc.rotor is not None else np.inf, traj.t_land))
    return FlightResult(
        log=log,
        outcome=outcome,
        t_end=float(tt[-1]),
        t_detect=t_det,
        detected_rotor=det_rotor,
        touchdown_speed=touchdown,
        min_clearance=clear,
        max_dev_after_fail=float(dev[after].max()) if after.any() else float("nan"),
        rms_dev_recovered=float(np.sqrt(np.mean(dev[rec] ** 2))) if rec.sum() > 10 and outcome == "landed" else None,
        max_alt_loss=float(np.max(log["ref"][fly_phase, 2] - log["pos"][fly_phase, 2])) if fly_phase.any() else float("nan"),
        rms_track_nominal=float(np.sqrt(np.mean(dev[nom] ** 2))) if nom.any() else float("nan"),
        rms_est_err=float(np.sqrt(np.mean(np.sum((log["est_pos"] - log["pos"]) ** 2, axis=1)))),
        plan_ms=None if pinfo is None else pinfo.wall_ms,
        plan_rollouts=None if pinfo is None else pinfo.rollouts,
        predicted_clearance=None if pinfo is None else pinfo.predicted_clearance,
    )


# --------------------------------------------------------------------------- sweeps
def _r(x: float | None, nd: int = 3) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def summarize(results: list[tuple[dict[str, object], FlightResult]]) -> dict[str, object]:
    n = len(results)
    ok = [r for _, r in results if r.outcome == "landed"]
    outcomes: dict[str, int] = {}
    for _, r in results:
        outcomes[r.outcome] = outcomes.get(r.outcome, 0) + 1
    delays = [r.t_detect - float(k["t_fail"]) for k, r in results if r.t_detect is not None and k.get("rotor") is not None]  # type: ignore[arg-type]
    correct = [r.detected_rotor == k["rotor"] for k, r in results if r.t_detect is not None and k.get("rotor") is not None]
    out: dict[str, object] = {
        "runs": n,
        "landed": len(ok),
        "survival_rate": _r(len(ok) / n if n else float("nan")),
        "outcomes": outcomes,
    }
    no_fail = [r for k, r in results if k.get("rotor") is None]
    if no_fail:
        out["false_alarms"] = sum(r.t_detect is not None for r in no_fail)
    trk = [r.rms_track_nominal for _, r in results if np.isfinite(r.rms_track_nominal)]
    if trk:
        out["rms_tracking_before_failure_m"] = {"median": _r(float(np.median(trk))), "max": _r(float(np.max(trk)))}
    est = [r.rms_est_err for _, r in results if r.rms_est_err > 0]
    if est:
        out["rms_position_estimate_error_m"] = {"median": _r(float(np.median(est))), "max": _r(float(np.max(est)))}
    plans = [r for _, r in results if r.plan_ms is not None]
    if plans:
        out["plan_wall_ms"] = {
            "median": _r(float(np.median([r.plan_ms for r in plans])), 0),
            "max": _r(float(np.max([r.plan_ms for r in plans])), 0),
        }
        out["plan_rollouts_median"] = _r(float(np.median([r.plan_rollouts or 0 for r in plans])), 1)
        errs = [
            abs(r.predicted_clearance - r.min_clearance)
            for r in plans
            if r.predicted_clearance is not None and np.isfinite(r.predicted_clearance) and np.isfinite(r.min_clearance)
        ]
        if errs:
            out["predicted_vs_actual_clearance_abs_err_m"] = {
                "median": _r(float(np.median(errs))),
                "max": _r(float(np.max(errs))),
            }
    if delays:
        out["detection_delay_ms"] = {
            "median": _r(1e3 * float(np.median(delays)), 1),
            "min": _r(1e3 * float(np.min(delays)), 1),
            "max": _r(1e3 * float(np.max(delays)), 1),
        }
        out["isolation_correct"] = f"{sum(correct)}/{len(correct)}"
    if ok:
        devs = [r.max_dev_after_fail for r in ok]
        rms = [r.rms_dev_recovered for r in ok if r.rms_dev_recovered is not None]
        td = [r.touchdown_speed for r in ok if r.touchdown_speed is not None]
        out["max_dev_after_fail_m"] = {"median": _r(float(np.median(devs))), "max": _r(float(np.max(devs)))}
        if rms:
            out["rms_dev_after_recovery_m"] = {"median": _r(float(np.median(rms))), "max": _r(float(np.max(rms)))}
        if td:
            out["touchdown_speed_mps"] = {"median": _r(float(np.median(td))), "max": _r(float(np.max(td)))}
        out["min_pillar_clearance_m"] = _r(float(np.min([r.min_clearance for r in ok])))
        out["max_altitude_loss_m"] = {
            "median": _r(float(np.median([r.max_alt_loss for r in ok]))),
            "max": _r(float(np.max([r.max_alt_loss for r in ok]))),
        }
    return out


_SIMS: dict[tuple[Pillar, ...], QuadSim] = {}


def _run_task(
    task: tuple[str, Callable[[int, float, int], Scenario], int, float, int, tuple[Pillar, ...], RelaxedHoverGains | None],
) -> tuple[dict[str, object], FlightResult]:
    kind, make_scenario, rotor, tf, seed, pillars, gains = task
    sim = _SIMS.get(pillars)
    if sim is None:
        sim = _SIMS[pillars] = make_sim(pillars)
    sc = make_scenario(rotor, tf, seed)
    r = fly(kind, sc, sim, gains=gains)
    r.log = {}  # keep worker -> parent traffic small; sweeps only need the scalars
    return {"rotor": sc.rotor, "t_fail": tf, "seed": seed}, r


def sweep(
    kinds: tuple[str, ...],
    rotors: tuple[int, ...],
    t_fails: tuple[float, ...],
    seeds: tuple[int, ...],
    make_scenario: Callable[[int, float, int], Scenario],
    pillars: tuple[Pillar, ...] = PILLARS,
    verbose: bool = True,
    gains: RelaxedHoverGains | None = None,
    jobs: int = 1,
) -> tuple[dict[str, object], dict[str, list[dict[str, object]]]]:
    """Run every (kind, rotor, t_fail, seed) combination; ``jobs`` > 1 spreads the runs over worker processes
    (``make_scenario`` must then be picklable: a module-level function or a ``functools.partial`` of one)."""
    summary: dict[str, object] = {}
    rows: dict[str, list[dict[str, object]]] = {}
    for kind in kinds:
        tasks = [(kind, make_scenario, rotor, tf, seed, pillars, gains) for rotor in rotors for tf in t_fails for seed in seeds]
        if jobs > 1:
            import multiprocessing as mp

            with mp.get_context("spawn").Pool(jobs) as pool:
                res = pool.map(_run_task, tasks, chunksize=1)
        else:
            res = [_run_task(t) for t in tasks]
        rows[kind] = []
        for key, r in res:
            tf = float(key["t_fail"])  # type: ignore[arg-type]
            rows[kind].append(
                {
                    **key,
                    "outcome": r.outcome,
                    "t_end": _r(r.t_end, 2),
                    "detect_delay_ms": None if r.t_detect is None else _r(1e3 * (r.t_detect - tf), 1),
                    "detected_rotor": r.detected_rotor,
                    "max_dev_m": _r(r.max_dev_after_fail),
                    "min_clearance_m": _r(r.min_clearance),
                    "touchdown_mps": _r(r.touchdown_speed),
                    **(
                        {}
                        if r.plan_ms is None
                        else {"plan_ms": _r(r.plan_ms, 0), "predicted_clearance_m": _r(r.predicted_clearance)}
                    ),
                }
            )
        summary[kind] = summarize(res)
        if verbose:
            print(kind, json.dumps(summary[kind]), flush=True)
    return summary, rows


def scenario_clutter(rotor: int, t_fail: float, seed: int) -> Scenario:
    return Scenario(rotor=rotor, t_fail=t_fail, seed=seed)


def scenario_wind(rotor: int, t_fail: float, seed: int) -> Scenario:
    """Clutter + a steady 1.5 N crosswind from a random direction + a 4 N gust 0.5 s after the failure."""
    rng = np.random.default_rng(500 + seed)
    a = rng.uniform(0, 2 * np.pi)
    b = rng.uniform(0, 2 * np.pi)
    wind = 1.5 * np.array([np.cos(a), np.sin(a), 0.0])
    gust = Gust(t_fail + 0.5, 0.6, 4.0 * np.array([np.cos(b), np.sin(b), 0.0]))
    return Scenario(rotor=rotor, t_fail=t_fail, seed=seed, wind=wind, gust=gust)


def scenario_low(rotor: int, t_fail: float, seed: int) -> Scenario:
    """Low pass: the same slalom flown at 0.6 m above the floor (no ground effect is modelled)."""
    wp = WAYPOINTS.copy()
    wp[:, 2] = 0.6
    return Scenario(rotor=rotor, t_fail=t_fail, seed=seed, traj=SlalomThenLand(wp))


FAILURE_AWARE_YAW = float(np.pi / 2)  # round 2: body y (the X2's post-failure drift axis) along the path


# a ~10x cheaper planner (fewer candidates, one agility profile, shorter and sparser rollouts) to show the trade-off
FAST_PLANNER = PlannerConfig(radii=(0.0, 1.0, 2.0, 3.0), n_dirs=8, horizon=1.2, rollout_every=4, profiles=((2.0, 1.0, 0.6),))


def variant(
    base: Callable[[int, float, int], Scenario],
    rotor: int,
    t_fail: float,
    seed: int,
    yaw_offset: float | None = FAILURE_AWARE_YAW,
    estimated: bool = False,
    no_failure: bool = False,
    planner: PlannerConfig | None = None,
) -> Scenario:
    """Round-2 version of a scenario: failure-aware heading and/or ESKF state (use with ``functools.partial``)."""
    sc = base(rotor, t_fail, seed)
    wp = sc.traj.waypoints if sc.traj is not None else WAYPOINTS
    sc.traj = SlalomThenLand(wp, yaw_offset=yaw_offset)
    sc.estimated = estimated
    sc.planner = planner
    if no_failure:
        sc.rotor = None
    return sc


def pillars_pushed(extra: float, pillars: tuple[Pillar, ...] = PILLARS) -> tuple[Pillar, ...]:
    """Move every pillar ``extra`` metres further away from the nearest point of the reference path."""
    traj = SlalomThenLand(WAYPOINTS)
    pts = np.array([traj(t).pos[:2] for t in np.linspace(traj.t0, traj.t0 + traj.t_path, 400)])
    out = []
    for p in pillars:
        c = np.array([p.x, p.y])
        near = pts[np.argmin(np.linalg.norm(pts - c, axis=1))]
        d = (c - near) / max(float(np.linalg.norm(c - near)), 1e-9)
        out.append(Pillar(float(c[0] + extra * d[0]), float(c[1] + extra * d[1]), p.radius, p.height))
    return tuple(out)


def plot_examples(out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sim = make_sim()
    sc = Scenario(rotor=0, t_fail=EXAMPLE_T_FAIL, seed=0)
    runs = {k: fly(k, sc, sim) for k in ("PID", "FT")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    for p in PILLARS:
        ax.add_patch(plt.Circle((p.x, p.y), p.radius, color="#8a6a4a"))
        ax.add_patch(plt.Circle((p.x, p.y), p.radius + DRONE_RADIUS, color="#8a6a4a", alpha=0.12))
    ref = runs["FT"].log["ref"]
    ax.plot(ref[:, 0], ref[:, 1], color="0.6", lw=1.2, ls="--", label="reference")
    colors = {"PID": "#d62728", "FT": "#1f77b4"}
    labels = {"PID": "cascaded PID (baseline)", "FT": "fault-tolerant (detector + relaxed hover)"}
    for k, r in runs.items():
        ax.plot(r.log["pos"][:, 0], r.log["pos"][:, 1], color=colors[k], lw=1.6, label=f"{labels[k]}: {r.outcome}")
        kf = int(np.searchsorted(r.log["t"], sc.t_fail))
        ax.plot(*r.log["pos"][kf, :2], "kx", ms=9)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Top view: rotor 1 fails at t = {sc.t_fail:.1f} s (x marks the failure)")
    ax.legend(loc="lower left", fontsize=8)
    ax = axes[1]
    for k, r in runs.items():
        dev = np.linalg.norm(r.log["pos"] - r.log["ref"], axis=1)
        ax.plot(r.log["t"], dev, color=colors[k], label=labels[k])
        ax.plot(r.log["t"], r.log["pos"][:, 2], color=colors[k], ls=":", lw=1.0)
    ft = runs["FT"]
    if ft.t_detect is not None:
        ax.axvline(ft.t_detect, color="k", lw=0.8, ls="--")
        ax.text(ft.t_detect + 0.1, ax.get_ylim()[1] * 0.9, f"detected after {1e3 * (ft.t_detect - sc.t_fail):.0f} ms", fontsize=8)
    ax.axvline(sc.t_fail, color="r", lw=0.8)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("tracking error [m] (solid), altitude [m] (dotted)")
    ax.set_title("Error to reference")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sweep for a smoke test")
    ap.add_argument("--gif", action="store_true", help="also render media/rotor_failure.gif and media/rotor_failure_replan.gif")
    ap.add_argument(
        "--only",
        nargs="*",
        default=["r2_clutter", "r2_eskf", "r2_open", "r2_wind", "r2_low", "r2_false_alarms"],
        help="round-1 sections: clutter hover wind low nominal clearance ablation; "
        "round-2 sections: r2_clutter r2_eskf r2_fast r2_open r2_wind r2_low r2_false_alarms",
    )
    ap.add_argument("--jobs", type=int, default=3, help="worker processes for the round-2 sweeps")
    args = ap.parse_args()
    out = Path("results")
    out.mkdir(exist_ok=True)
    seeds = (0, 1) if args.quick else (0, 1, 2)
    t_fails = (4.0, 7.0) if args.quick else (3.0, 4.5, 6.0, 7.5, 9.0, 10.5)
    rotors = (0, 1, 2, 3)
    path = out / "fault_metrics.json"
    report: dict[str, object] = json.loads(path.read_text()) if path.exists() else {}
    t0 = time.time()
    if "clutter" in args.only:
        s, rows = sweep(("PID", "LQR", "FT"), rotors, t_fails, seeds, scenario_clutter)
        report["clutter"] = {
            "summary": s,
            "runs": rows,
            "setup": "slalom through 10 pillars at 1 m/s, rotor fails at t_fail, then land",
        }
    if "wind" in args.only:
        s, rows = sweep(("PID", "FT"), rotors, t_fails, seeds, scenario_wind)
        report["clutter_wind"] = {
            "summary": s,
            "runs": rows,
            "setup": "as clutter + 1.5 N steady wind (random dir) + 4 N gust 0.5 s after failure",
        }
    if "low" in args.only:
        s, rows = sweep(("PID", "FT"), rotors, t_fails, seeds, scenario_low)
        report["clutter_low"] = {"summary": s, "runs": rows, "setup": "as clutter but flown at 0.6 m altitude"}
    if "hover" in args.only:
        s, rows = sweep(("FT",), rotors, t_fails, seeds, scenario_clutter, pillars=(), verbose=True)
        report["open_space"] = {"summary": s, "runs": rows, "setup": "same path, no pillars: transient drift without obstacles"}
    if "clearance" in args.only:
        res: dict[str, object] = {}
        for extra in (0.0, 0.25, 0.5, 0.75, 1.0):
            s, _ = sweep(("FT",), rotors, t_fails, (0,), scenario_clutter, pillars=pillars_pushed(extra), verbose=False)
            ft = s["FT"]
            assert isinstance(ft, dict)
            res[f"{0.67 + extra:.2f}"] = {"survival_rate": ft["survival_rate"], "landed": ft["landed"], "runs": ft["runs"]}
            print("clearance", 0.67 + extra, res[f"{0.67 + extra:.2f}"], flush=True)
        report["clearance_sweep"] = {
            "setup": "FT only, seed 0, 4 rotors x 6 failure times; pillars pushed away from the path. "
            "Key = rotor-tip-to-pillar-surface clearance along the reference [m]",
            "results": res,
        }
    if "ablation" in args.only:
        variants: dict[str, RelaxedHoverGains] = {
            "default": RelaxedHoverGains(),
            "thrust_projection_0.5": RelaxedHoverGains(thrust_projection=0.5),
            "thrust_projection_1": RelaxedHoverGains(thrust_projection=1.0),
            "thrust_projection_2": RelaxedHoverGains(thrust_projection=2.0),
            "spinup_boost_0.3": RelaxedHoverGains(spinup_boost=0.3),
            "spinup_boost_1.0": RelaxedHoverGains(spinup_boost=1.0),
            "max_tilt_25deg": RelaxedHoverGains(max_tilt_deg=25.0),
            "max_tilt_60deg": RelaxedHoverGains(max_tilt_deg=60.0),
        }
        abl: dict[str, object] = {}
        for name, gk in variants.items():
            s, _ = sweep(("FT",), rotors, t_fails, (0,), scenario_clutter, verbose=False, gains=gk)
            ft = s["FT"]
            assert isinstance(ft, dict)
            abl[name] = {k: ft.get(k) for k in ("survival_rate", "landed", "runs", "max_dev_after_fail_m")}
            print("ablation", name, abl[name], flush=True)
        report["ablation"] = {"setup": "FT only, clutter, seed 0, 4 rotors x 6 failure times", "results": abl}
    if "nominal" in args.only:
        # false alarms: no failure at all, but with wind and a gust
        def nominal(rotor: int, t_fail: float, seed: int) -> Scenario:
            sc = scenario_wind(rotor, t_fail, seed)
            sc.rotor = None
            return sc

        s, rows = sweep(("FT",), (0,), (5.0,), tuple(range(10)), nominal)
        report["no_failure_false_alarms"] = {
            "summary": s,
            "runs": rows,
            "setup": "no rotor failure, wind + gust; any detection is a false alarm",
        }
    r2 = report.setdefault("round2", {})
    assert isinstance(r2, dict)
    r2["setup"] = (
        "Round 2. Same 72-run protocol (4 rotors x 6 failure times x 3 seeds) and success criterion as round 1. "
        "'heading' = failure-aware yaw (body y along the path); 'FT+R' = fault-tolerant controller + post-failure "
        "replanning to an emergency landing spot; 'eskf' = controllers and detector run on ESKF-estimated state "
        "(noisy, biased gyro + noisy accelerometer at 200 Hz, 3 cm position fixes + heading at 50 Hz)."
    )

    def r2_sweep(
        name: str,
        kind: str,
        base: Callable[[int, float, int], Scenario],
        pillars: tuple[Pillar, ...] = PILLARS,
        seeds_: tuple[int, ...] = seeds,
        rotors_: tuple[int, ...] = rotors,
        t_fails_: tuple[float, ...] = t_fails,
        yaw_offset: float | None = FAILURE_AWARE_YAW,
        estimated: bool = False,
        no_failure: bool = False,
        planner: PlannerConfig | None = None,
    ) -> None:
        mk = partial(variant, base, yaw_offset=yaw_offset, estimated=estimated, no_failure=no_failure, planner=planner)
        s_, rows_ = sweep((kind,), rotors_, t_fails_, seeds_, mk, pillars=pillars, verbose=False, jobs=args.jobs)
        r2[name] = {
            "summary": s_[kind],
            "runs": rows_[kind],
            "variant": {
                "controller": kind,
                "pillars": bool(pillars),
                "failure_aware_heading": yaw_offset is not None,
                "estimated_state": estimated,
                "scenario": base.__name__,
                "planner": "default" if planner is None else repr(planner),
            },
        }
        print(name, json.dumps(s_[kind]), f"({time.time() - t0:.0f} s)", flush=True)
        path.write_text(json.dumps(report, indent=1))

    if "r2_clutter" in args.only:
        r2_sweep("clutter_FT_heading", "FT", scenario_clutter)
        r2_sweep("clutter_FT+R_yaw0", "FT+R", scenario_clutter, yaw_offset=None)
        r2_sweep("clutter_FT+R", "FT+R", scenario_clutter)
    if "r2_eskf" in args.only:
        r2_sweep("clutter_FT_yaw0_eskf", "FT", scenario_clutter, yaw_offset=None, estimated=True)
        r2_sweep("clutter_FT+R_eskf", "FT+R", scenario_clutter, estimated=True)
    if "r2_fast" in args.only:
        r2_sweep("clutter_FT+R_fastplanner", "FT+R", scenario_clutter, planner=FAST_PLANNER)
    if "r2_open" in args.only:
        r2_sweep("open_space_FT+R", "FT+R", scenario_clutter, pillars=())
    if "r2_wind" in args.only:
        r2_sweep("wind_FT+R", "FT+R", scenario_wind)
        r2_sweep("wind_FT+R_eskf", "FT+R", scenario_wind, estimated=True)
    if "r2_low" in args.only:
        r2_sweep("low_FT+R", "FT+R", scenario_low)
        r2_sweep("low_FT+R_eskf", "FT+R", scenario_low, estimated=True)
    if "r2_false_alarms" in args.only:
        for est_ in (False, True):
            r2_sweep(
                f"no_failure_wind_FT+R{'_eskf' if est_ else ''}",
                "FT+R",
                scenario_wind,
                seeds_=tuple(range(10)),
                rotors_=(0,),
                t_fails_=(5.0,),
                estimated=est_,
                no_failure=True,
            )
    report["config"] = {
        "yaw_damping": DEFAULT_YAW_DAMPING,
        "gyro_noise_std_detector": 0.005,
        "physics_hz": 200,
        "motor_tau_s": 0.02,
    }
    path.write_text(json.dumps(report, indent=1))
    if any(k in args.only for k in ("clutter", "hover", "wind", "low")):
        plot_examples(Path("media/rotor_failure_example.png"))
    print(f"done in {time.time() - t0:.0f} s -> {path}")
    if args.gif:
        from quadctl.render import render_replan_comparison, render_rotor_failure

        for p in (render_rotor_failure(), render_replan_comparison()):
            print(f"wrote {p}")


if __name__ == "__main__":
    main()
