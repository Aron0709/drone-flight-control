"""Online hover-thrust / mass estimation from the accelerometer.

The accelerometer of a multirotor measures specific force, whose body-z
component is ``a_z = (T + F_ext,z) / m``.  With the rotor thrust ``T`` known
(from the motor model), ``T / a_z`` is a direct measurement of the vehicle
mass.  A first-order low-pass filter turns it into an estimate that converges
within ~1 s after a payload pickup, which the controllers use in their thrust
feed-forward - much faster than waiting for an integrator to wind up.
(PX4 does the same thing with its "hover thrust estimator".)
"""

from __future__ import annotations

import numpy as np

from quadctl.sim import State


class MassEstimator:
    def __init__(self, nominal_mass: float, dt: float, tau: float = 0.3, bounds: tuple[float, float] = (0.5, 3.0)) -> None:
        self.m_nom = nominal_mass
        self.alpha = 1.0 - np.exp(-dt / tau)
        self.lo, self.hi = bounds[0] * nominal_mass, bounds[1] * nominal_mass
        self.reset()

    def reset(self) -> None:
        self.m_hat = self.m_nom

    def update(self, state: State) -> float:
        a_z = state.accel_z
        thrust = float(np.sum(state.act))
        if np.isfinite(a_z) and a_z > 2.0 and thrust > 1.0:  # skip near-free-fall samples
            m_meas = thrust / a_z
            self.m_hat += self.alpha * (np.clip(m_meas, self.lo, self.hi) - self.m_hat)
        return self.m_hat
