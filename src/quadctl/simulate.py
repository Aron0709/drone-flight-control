"""Closed-loop simulation runner with logging."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from quadctl.rotations import Array, quat_to_mat
from quadctl.sim import QuadSim, State
from quadctl.trajectory import Trajectory

if TYPE_CHECKING:
    from quadctl.controllers.base import Controller
    from quadctl.estimation import Estimator


@dataclass
class Log:
    t: list[float] = field(default_factory=list)
    pos: list[Array] = field(default_factory=list)
    vel: list[Array] = field(default_factory=list)
    quat: list[Array] = field(default_factory=list)
    omega: list[Array] = field(default_factory=list)
    ref: list[Array] = field(default_factory=list)
    cmd: list[Array] = field(default_factory=list)
    est_pos: list[Array] = field(default_factory=list)
    est_quat: list[Array] = field(default_factory=list)
    force: list[Array] = field(default_factory=list)
    solve_ms: list[float] = field(default_factory=list)

    def arrays(self) -> dict[str, Array]:
        return {k: np.asarray(v) for k, v in self.__dict__.items()}


def tilt_deg(quat: Array) -> float:
    return float(np.degrees(np.arccos(np.clip(quat_to_mat(quat)[2, 2], -1.0, 1.0))))


def run(
    sim: QuadSim,
    controller: Controller,
    traj: Trajectory,
    duration: float,
    estimator: Estimator | None = None,
    crash_tilt_deg: float = 80.0,
    on_step: Callable[[QuadSim, float], None] | None = None,
) -> dict[str, Array]:
    """Simulate ``duration`` seconds; controller runs every physics step (200 Hz by default).

    The result dict contains logged arrays plus ``crashed`` (1.0 if the vehicle
    flipped past ``crash_tilt_deg`` or hit the ground).
    """
    import time

    controller.reset()
    if estimator is not None:
        estimator.reset(sim.state())
    log = Log()
    n = int(round(duration / sim.dt))
    crashed = 0.0
    for _ in range(n):
        t = sim.t
        if on_step is not None:
            on_step(sim, t)  # scripted events, e.g. a payload pickup
        truth = sim.state()
        meas: State = truth if estimator is None else estimator.update(sim)
        ref = traj(t)
        t0 = time.perf_counter()
        u = controller(t, meas, ref, traj)
        log.solve_ms.append((time.perf_counter() - t0) * 1e3)
        log.t.append(t)
        log.pos.append(truth.pos)
        log.vel.append(truth.vel)
        log.quat.append(truth.quat)
        log.omega.append(truth.omega)
        log.ref.append(ref.pos)
        log.cmd.append(np.asarray(u).copy())
        log.est_pos.append(meas.pos)
        log.est_quat.append(meas.quat)
        log.force.append(sim.external_force(t))
        sim.step(u)
        if tilt_deg(truth.quat) > crash_tilt_deg or truth.pos[2] < 0.05 or not np.all(np.isfinite(truth.pos)):
            crashed = 1.0
            break
    out = log.arrays()
    out["crashed"] = np.array(crashed)
    return out
