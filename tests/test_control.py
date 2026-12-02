import numpy as np
import pytest

from quadctl.controllers.lqr import LQRController
from quadctl.controllers.mpc import MPCController
from quadctl.controllers.pid import CascadedPID
from quadctl.estimation import ESKF
from quadctl.metrics import rmse, step_metrics
from quadctl.sim import Gust, QuadSim
from quadctl.simulate import run
from quadctl.trajectory import Figure8, Hover, Step

START = np.array([0.0, 0.0, 1.0])
END = np.array([1.0, 0.0, 1.5])


@pytest.fixture(scope="module")
def sim() -> QuadSim:
    return QuadSim()


def _make(name: str, sim: QuadSim):  # type: ignore[no-untyped-def]
    return {
        "pid": lambda: CascadedPID(sim.nominal, sim.dt),
        "lqr": lambda: LQRController(sim.nominal, sim.dt),
        "mpc": lambda: MPCController(sim.nominal, sim.dt, horizon=15),
    }[name]()


def test_lqr_closed_loop_is_stable(sim: QuadSim) -> None:
    c = LQRController(sim.nominal, sim.dt)
    assert np.max(np.abs(c.closed_loop_eigs())) < 1.0


@pytest.mark.parametrize("name", ["pid", "lqr", "mpc"])
def test_step_response(sim: QuadSim, name: str) -> None:
    sim.reset(START)
    log = run(sim, _make(name, sim), Step(START, END, 0.5), 4.0)
    assert not log["crashed"]
    m = step_metrics(log["t"], log["pos"][:, 0], 0.0, 1.0, 0.5)
    assert m.overshoot_pct < 10.0
    assert np.linalg.norm(log["pos"][-1] - END) < 0.05


@pytest.mark.parametrize("name", ["pid", "lqr"])
def test_heading_invariance(sim: QuadSim, name: str) -> None:
    yaw = np.pi / 2
    sim.reset(START, yaw=yaw)
    log = run(sim, _make(name, sim), Step(START, END, 0.5, yaw=yaw), 4.0)
    assert not log["crashed"]
    assert np.linalg.norm(log["pos"][-1] - END) < 0.05


def test_naive_world_frame_lqr_fails_at_90deg_heading(sim: QuadSim) -> None:
    yaw = np.pi / 2
    sim.reset(START, yaw=yaw)
    log = run(sim, LQRController(sim.nominal, sim.dt, yaw_frame=False), Step(START, END, 0.5, yaw=yaw), 4.0)
    assert log["crashed"] or np.linalg.norm(log["pos"][-1] - END) > 0.3


def test_gust_recovery(sim: QuadSim) -> None:
    hover = np.array([0.0, 0.0, 1.5])
    sim.reset(hover)
    sim.gusts = [Gust(0.5, 0.6, np.array([6.0, 0.0, 0.0]))]
    try:
        log = run(sim, _make("pid", sim), Hover(hover), 4.0)
    finally:
        sim.gusts = []
    err = np.linalg.norm(log["pos"] - hover, axis=1)
    assert err.max() > 0.05  # the gust really pushed the drone
    assert err[-1] < 0.03


def test_payload_with_mass_adaptation(sim: QuadSim) -> None:
    hover = np.array([0.0, 0.0, 1.5])
    sim.reset(hover)
    ctrl = LQRController(sim.nominal, sim.dt)
    try:
        log = run(sim, ctrl, Hover(hover), 4.0, on_step=lambda s, t: s.set_mass_scale(1.3 if t > 0.5 else 1.0))
    finally:
        sim.set_mass_scale(1.0)
    assert ctrl.mass_est is not None
    assert ctrl.mass_est.m_hat == pytest.approx(1.3 * 1.325, rel=0.03)
    assert abs(log["pos"][-1, 2] - 1.5) < 0.03


def test_figure8_tracking_with_eskf(sim: QuadSim) -> None:
    c = np.array([0.0, 0.0, 1.5])
    sim.reset(c)
    log = run(sim, _make("pid", sim), Figure8(c), 8.0, estimator=ESKF(seed=0))
    assert not log["crashed"]
    k0 = int(3.0 / sim.dt)
    assert rmse(log["pos"][k0:], log["ref"][k0:]) < 0.10
    assert rmse(log["pos"], log["est_pos"]) < 0.05
