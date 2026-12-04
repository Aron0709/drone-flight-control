"""Round 2: post-failure replanning, failure-aware heading and fault-tolerant flight on estimated state."""

import numpy as np
import pytest

from quadctl.controllers.pid import CascadedPID
from quadctl.estimation import ESKF
from quadctl.fault import DEFAULT_YAW_DAMPING, DetectorConfig, FaultTolerantController
from quadctl.fault_experiments import (
    FAILURE_AWARE_YAW,
    PILLARS,
    WAYPOINTS,
    Scenario,
    SlalomThenLand,
    fly,
    make_sim,
    scenario_clutter,
    variant,
)
from quadctl.replan import EmergencyTrajectory, eval_poly, quintic, tip_clearance
from quadctl.sim import Pillar, QuadSim
from quadctl.simulate import run
from quadctl.trajectory import Hover


def test_quintic_boundary_conditions() -> None:
    p0, v0, a0 = np.array([0.0, 1.0, 2.0]), np.array([1.0, -0.5, 0.0]), np.array([0.2, 0.0, 0.0])
    p1 = np.array([2.0, 0.0, 1.5])
    c = quintic(p0, v0, a0, p1, 3.0)
    p, v, a = eval_poly(c, 0.0)
    assert np.allclose(p, p0) and np.allclose(v, v0) and np.allclose(a, a0)
    p, v, a = eval_poly(c, 3.0)
    assert np.allclose(p, p1) and np.allclose(v, 0.0, atol=1e-9) and np.allclose(a, 0.0, atol=1e-9)


def test_emergency_trajectory_is_continuous_and_lands() -> None:
    p0, v0 = np.array([0.0, 0.0, 1.5]), np.array([1.0, 0.3, 0.0])
    tgt = np.array([-1.0, 1.0, 1.5])
    tr = EmergencyTrajectory(2.0, p0, v0, tgt, latency=0.1, v_max=0.6, a_max=1.0)
    assert np.allclose(tr(2.0).pos, p0) and np.allclose(tr(2.0).vel, v0)
    eps = 1e-6
    for t in (tr.t_switch, tr.t_switch + tr.t_move):  # no jumps at the segment boundaries
        assert np.linalg.norm(tr(t - eps).pos - tr(t + eps).pos) < 1e-4
        assert np.linalg.norm(tr(t - eps).vel - tr(t + eps).vel) < 1e-3
    assert np.allclose(tr(tr.t_land).pos, tgt)
    assert tr(tr.t_land + 1.0).pos[2] == pytest.approx(1.5 - tr.land_rate)
    speeds = [np.linalg.norm(tr(t).vel) for t in np.arange(tr.t_switch, tr.t_switch + tr.t_move, 0.02)]
    assert max(speeds) <= max(0.6, np.linalg.norm(tr(tr.t_switch).vel)) * 1.06


def test_tip_clearance() -> None:
    pil = (Pillar(1.0, 0.0, radius=0.2),)
    c = tip_clearance(np.array([[0.0, 0.0], [3.0, 0.0]]), pil)
    assert c == pytest.approx([1.0 - 0.2 - 0.36, 2.0 - 0.2 - 0.36])
    assert np.isinf(tip_clearance(np.zeros(2), ()))[0]


def test_failure_aware_heading() -> None:
    tr = SlalomThenLand(WAYPOINTS, yaw_offset=FAILURE_AWARE_YAW)
    t = tr.t0 + 2.0
    v = tr(t).vel
    assert tr(t).yaw == pytest.approx(np.arctan2(v[1], v[0]) + np.pi / 2)
    assert SlalomThenLand(WAYPOINTS)(t).yaw == 0.0  # round-1 default unchanged


def test_replanning_escapes_where_round1_hits_a_pillar() -> None:
    """Rotor 2 dies at t = 3 s just before the tightest gate: the round-1 controller (re-join the path, yaw 0) hits
    a pillar; failure-aware heading + replanning lands, and the planner's twin predicted the clearance it got."""
    sim = make_sim()
    old = fly("FT", Scenario(rotor=1, t_fail=3.0, seed=0), sim)
    assert old.outcome == "hit_pillar"
    new = fly("FT+R", variant(scenario_clutter, 1, 3.0, 0), sim)
    assert new.outcome == "landed"
    assert new.min_clearance > 0.3
    assert new.predicted_clearance is not None and abs(new.predicted_clearance - new.min_clearance) < 0.1
    assert new.touchdown_speed is not None and new.touchdown_speed < 1.0
    assert min(tip_clearance(new.log["pos"][-1:, :2], PILLARS)) > 0.5  # landed in free space


def test_relaxed_hover_on_eskf_state() -> None:
    """The fault-tolerant controller and the detector work on estimated state while the airframe spins."""
    sim = QuadSim(yaw_damping=DEFAULT_YAW_DAMPING)
    hover = np.array([0.0, 0.0, 2.0])

    def kill(s: QuadSim, t: float) -> None:
        if t >= 0.5:
            s.fail_rotor(3)

    sim.reset(hover)
    ft = FaultTolerantController(CascadedPID(sim.nominal, sim.dt), sim.nominal, sim.dt, detector_cfg=DetectorConfig(gyro_std=0.0))
    log = run(sim, ft, Hover(hover), 4.0, estimator=ESKF(seed=3), on_step=kill)
    assert not log["crashed"]
    assert ft.detector.detected == 3
    assert ft.t_detect is not None and ft.t_detect - 0.5 < 0.15
    err = np.linalg.norm(log["est_pos"] - log["pos"], axis=1)
    assert err[-200:].max() < 0.1  # the ESKF keeps up with a ~10 rad/s spin
    assert np.linalg.norm(log["pos"][-1] - hover) < 0.5
