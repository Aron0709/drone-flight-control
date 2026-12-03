import numpy as np
import pytest

from quadctl.controllers.pid import CascadedPID
from quadctl.fault import (
    DEFAULT_YAW_DAMPING,
    DetectorConfig,
    FaultTolerantController,
    RelaxedHoverController,
    RotorFaultDetector,
    mujoco_rate_dynamics,
    project_collective,
    relaxed_hover_trim,
)
from quadctl.fault_experiments import PILLARS, WAYPOINTS, Scenario, SlalomThenLand, fly, make_sim, pillar_clearance
from quadctl.sim import Pillar, QuadSim
from quadctl.simulate import run
from quadctl.trajectory import Hover

HOVER = np.array([0.0, 0.0, 2.0])


@pytest.fixture(scope="module")
def sim() -> QuadSim:
    return QuadSim(yaw_damping=DEFAULT_YAW_DAMPING)


@pytest.mark.parametrize("failed", [0, 1, 2, 3])
def test_trim_is_equilibrium_of_mujoco(sim: QuadSim, failed: int) -> None:
    """The analytic trim matches MuJoCo's own dynamics (up to its small fluid drag)."""
    tr = relaxed_hover_trim(sim.nominal, failed)
    assert tr.thrust[failed] == 0.0
    assert np.all(tr.thrust >= 0.0)
    assert tr.thrust.sum() * tr.n_body[2] == pytest.approx(sim.nominal.mass * sim.nominal.g, rel=1e-6)
    density = sim.model.opt.density
    sim.model.opt.density = 0.0  # analytic model has no fluid drag
    try:
        alpha = mujoco_rate_dynamics(sim.model)(tr.omega, tr.thrust)
    finally:
        sim.model.opt.density = density
    assert np.abs(alpha).max() < 1e-3
    # spin direction is set by the net reaction torque of the three remaining rotors
    assert np.sign(tr.spin) == np.sign(sim.nominal.alloc[3, [i for i in range(4) if i != failed]].sum())


def test_relaxed_hover_lqr_is_stable(sim: QuadSim) -> None:
    c = RelaxedHoverController(sim.nominal, sim.dt, failed=0)
    assert np.max(np.abs(np.linalg.eigvals(c.closed_loop))) < 1.0


def test_project_collective_keeps_sum_and_bounds() -> None:
    u = np.array([-3.0, 7.0, 9.0])
    out = project_collective(u, 12.0, 0.0, 13.0)
    assert out.sum() == pytest.approx(12.0, abs=1e-6)
    assert out.min() >= 0.0 and out.max() <= 13.0
    # plain clipping would have added 3 N of collective
    assert np.clip(u, 0, 13).sum() == pytest.approx(16.0)


def test_detector_no_false_alarm_and_detects_failure(sim: QuadSim) -> None:
    det = RotorFaultDetector(sim.nominal, sim.dt, DEFAULT_YAW_DAMPING, cfg=DetectorConfig(gyro_std=0.005, seed=1))
    ctrl = CascadedPID(sim.nominal, sim.dt)
    sim.reset(HOVER)
    ref = Hover(HOVER)
    t_fail = 1.0
    for _ in range(int(1.5 / sim.dt)):
        t = sim.t
        if t >= t_fail:
            sim.fail_rotor(2)
        st = sim.state()
        u = ctrl(t, st, ref(t))
        det.update(t, st.omega, u)
        if t < t_fail:
            assert det.detected is None, "false alarm before the failure"
        sim.step(u)
        if det.detected is not None:
            break
    assert det.detected == 2
    assert det.t_detect is not None and 0.0 < det.t_detect - t_fail < 0.1


def test_baseline_crashes_fault_tolerant_survives_hover(sim: QuadSim) -> None:
    def kill(s: QuadSim, t: float) -> None:
        if t >= 0.5:
            s.fail_rotor(1)

    sim.reset(HOVER)
    base = run(sim, CascadedPID(sim.nominal, sim.dt), Hover(HOVER), 3.0, on_step=kill)
    assert base["crashed"]
    sim.reset(HOVER)
    ft = FaultTolerantController(CascadedPID(sim.nominal, sim.dt), sim.nominal, sim.dt)
    log = run(sim, ft, Hover(HOVER), 3.0, on_step=kill)
    assert not log["crashed"]
    assert ft.detector.detected == 1
    assert np.linalg.norm(log["pos"][-1] - HOVER) < 1.5  # still in the air near the set-point
    w = log["omega"][-1]
    assert abs(w[2]) > 3.0  # yaw is given up: the body spins


def test_slalom_path_and_scene() -> None:
    traj = SlalomThenLand(WAYPOINTS)
    assert np.allclose(traj(0.0).pos, WAYPOINTS[0])
    assert np.allclose(traj(traj.t0 + traj.t_path + 0.1).pos, WAYPOINTS[-1])
    assert traj(traj.duration).pos[2] < 0.0  # landing reference goes below the floor
    clear = min(pillar_clearance(traj(t).pos, PILLARS) for t in np.arange(0.0, traj.duration, 0.1))
    assert clear > 0.5
    s = QuadSim(pillars=(Pillar(1.0, 0.0),))
    assert len(s.pillar_geoms) == 1


def test_nominal_slalom_lands_without_failure() -> None:
    r = fly("PID", Scenario(rotor=None), make_sim())
    assert r.outcome == "landed"
    assert r.touchdown_speed is not None and r.touchdown_speed < 1.0
