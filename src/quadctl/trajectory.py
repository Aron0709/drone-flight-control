"""Reference trajectories: (position, velocity, acceleration, yaw) as functions of time."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from quadctl.rotations import Array


@dataclass
class Reference:
    pos: Array
    vel: Array
    acc: Array
    yaw: float = 0.0


class Trajectory(Protocol):
    def __call__(self, t: float) -> Reference: ...


@dataclass
class Hover:
    pos: Array
    yaw: float = 0.0

    def __call__(self, t: float) -> Reference:
        return Reference(np.asarray(self.pos, float), np.zeros(3), np.zeros(3), self.yaw)


@dataclass
class Step:
    """Hold ``start`` until ``t_step`` then jump (discontinuously) to ``end``."""

    start: Array
    end: Array
    t_step: float = 0.5
    yaw: float = 0.0

    def __call__(self, t: float) -> Reference:
        p = self.start if t < self.t_step else self.end
        return Reference(np.asarray(p, float), np.zeros(3), np.zeros(3), self.yaw)


@dataclass
class Figure8:
    """Figure-8 (Lissajous 1:2) in the horizontal plane: x = A sin(th), y = B sin(2 th).

    A smooth-start time warp s(t) avoids an infinite-jerk start from rest.
    """

    center: Array
    ax: float = 1.5
    ay: float = 1.0
    period: float = 8.0
    ramp: float = 2.0

    def _phase(self, t: float) -> tuple[float, float, float]:
        """Return phase theta(t) and its first two derivatives (ramped angular speed)."""
        w = 2 * np.pi / self.period
        tr = self.ramp
        if t < tr:
            # angular speed ramps smoothly 0 -> w with a quintic; integrate analytically
            x = t / tr
            sm = 10 * x**3 - 15 * x**4 + 6 * x**5
            dsm = (30 * x**2 - 60 * x**3 + 30 * x**4) / tr
            integ = tr * (2.5 * x**4 - 3 * x**5 + x**6)
            return w * integ, w * sm, w * dsm
        theta_r = w * tr * 0.5
        return theta_r + w * (t - tr), w, 0.0

    def __call__(self, t: float) -> Reference:
        th, thd, thdd = self._phase(t)
        a, b = self.ax, self.ay
        pos = np.array([a * np.sin(th), b * np.sin(2 * th), 0.0])
        dp = np.array([a * np.cos(th), 2 * b * np.cos(2 * th), 0.0])
        ddp = np.array([-a * np.sin(th), -4 * b * np.sin(2 * th), 0.0])
        vel = dp * thd
        acc = ddp * thd**2 + dp * thdd
        return Reference(np.asarray(self.center, float) + pos, vel, acc, 0.0)
