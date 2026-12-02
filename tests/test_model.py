import numpy as np
import pytest

from quadctl.linearize import linearize_analytic, linearize_mujoco
from quadctl.mixer import Mixer
from quadctl.sim import QuadSim


@pytest.fixture(scope="module")
def sim() -> QuadSim:
    return QuadSim()


def test_params_match_menagerie(sim: QuadSim) -> None:
    p = sim.nominal
    assert p.mass == pytest.approx(1.325)
    # the Menagerie "hover" keyframe uses 3.2495625 N per rotor
    assert p.hover_thrust == pytest.approx(3.2495625, rel=1e-6)
    assert (p.f_min, p.f_max) == (0.0, 13.0)
    assert np.allclose(p.alloc[0], 1.0)
    assert np.allclose(np.abs(p.alloc[3]), 0.0201)


def test_open_loop_hover_is_equilibrium(sim: QuadSim) -> None:
    sim.reset(np.array([0.0, 0.0, 1.0]))
    for _ in range(200):
        sim.step(np.full(4, sim.nominal.hover_thrust))
    st = sim.state()
    assert np.linalg.norm(st.pos - [0, 0, 1]) < 1e-6
    assert np.linalg.norm(st.vel) < 1e-6


def test_mixer_roundtrip_and_saturation(sim: QuadSim) -> None:
    mx = Mixer(sim.nominal)
    w = np.array([14.0, 0.2, -0.1, 0.02])
    f = mx.mix(w[0], w[1:])
    assert np.allclose(mx.wrench(f), w)
    f_sat = mx.mix(50.0, np.array([5.0, 0.0, 1.0]))
    assert np.all(f_sat >= 0.0) and np.all(f_sat <= 13.0)


def test_fd_linearisation_matches_hand_derivation() -> None:
    sim = QuadSim()
    a_fd, b_fd = linearize_mujoco(0.005, 0.02)
    a_an, b_an = linearize_analytic(sim.nominal, 0.005, 0.02)
    assert a_fd.shape == (16, 16) and b_fd.shape == (16, 4)
    # gravity coupling of tilt into horizontal velocity: g * dt
    assert a_fd[6, 4] == pytest.approx(a_an[6, 4], rel=0.02)
    assert a_fd[7, 3] == pytest.approx(a_an[7, 3], rel=0.02)
    # motor lag block is identical (exact filter)
    assert np.allclose(a_fd[12:, 12:], a_an[12:, 12:], atol=1e-6)
    assert np.allclose(b_fd[12:], b_an[12:], atol=1e-6)
    # thrust -> vertical / angular acceleration: same sign pattern, within the
    # ~13 % semi-implicit-Euler vs exact-ZOH discretisation difference
    for r in (8, 9, 10, 11):
        assert np.all(np.sign(a_fd[r, 12:]) == np.sign(a_an[r, 12:]))
        assert np.allclose(a_fd[r, 12:], a_an[r, 12:], rtol=0.2, atol=1e-4)
