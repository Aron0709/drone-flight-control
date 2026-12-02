import numpy as np

from quadctl.metrics import recovery_time, step_metrics
from quadctl.trajectory import Figure8


def test_step_metrics_first_order() -> None:
    t = np.linspace(0, 10, 10001)
    y = 1 - np.exp(-t)  # tau = 1 s
    m = step_metrics(t, y, 0.0, 1.0, 0.0)
    assert abs(m.rise_time - np.log(9)) < 0.01  # 10-90 % rise of a first-order system
    assert m.overshoot_pct == 0.0
    assert abs(m.settling_time - np.log(50)) < 0.01  # 2 % band


def test_recovery_time() -> None:
    t = np.linspace(0, 5, 501)
    e = np.where(t < 2.0, 1.0, 0.0)
    assert abs(recovery_time(t, e, 1.0, 0.5) - 1.0) < 0.02


def test_figure8_derivatives_consistent() -> None:
    tr = Figure8(np.zeros(3))
    dt = 1e-4
    for t in (0.5, 1.7, 3.0, 6.2):
        r0, r1 = tr(t), tr(t + dt)
        assert np.allclose((r1.pos - r0.pos) / dt, r0.vel, atol=1e-3)
        assert np.allclose((r1.vel - r0.vel) / dt, r0.acc, atol=1e-2)
