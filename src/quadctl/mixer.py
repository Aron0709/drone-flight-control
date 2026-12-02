"""Control allocation: collective thrust + body torques -> individual rotor thrusts."""

from __future__ import annotations

import numpy as np

from quadctl.rotations import Array
from quadctl.sim import QuadParams


class Mixer:
    """Inverts the 4x4 allocation matrix derived from the MuJoCo actuator definitions.

    Saturation handling (priority: roll/pitch > collective > yaw):
      1. If the exact solution violates rotor limits, the yaw torque is reduced.
      2. The collective is then shifted so the roll/pitch differential fits.
      3. Final hard clip.
    """

    def __init__(self, params: QuadParams) -> None:
        self.p = params
        self.alloc = params.alloc
        self.alloc_inv = np.linalg.inv(params.alloc)

    def _ok(self, f: Array) -> bool:
        return bool(np.all(f >= self.p.f_min - 1e-9) and np.all(f <= self.p.f_max + 1e-9))

    def mix(self, thrust: float, torque: Array) -> Array:
        w = np.concatenate([[thrust], torque])
        f = self.alloc_inv @ w
        if self._ok(f):
            return f
        for yaw_scale in (0.5, 0.25, 0.0):
            w2 = w.copy()
            w2[3] *= yaw_scale
            f = self.alloc_inv @ w2
            if self._ok(f):
                return f
        span = f.max() - f.min()
        room = self.p.f_max - self.p.f_min
        if span <= room:
            if f.min() < self.p.f_min:
                f = f + (self.p.f_min - f.min())
            elif f.max() > self.p.f_max:
                f = f - (f.max() - self.p.f_max)
        return np.clip(f, self.p.f_min, self.p.f_max)

    def wrench(self, f: Array) -> Array:
        return self.alloc @ f
