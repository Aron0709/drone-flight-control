"""Common controller interface."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from quadctl.rotations import Array
from quadctl.sim import State
from quadctl.trajectory import Reference, Trajectory


class Controller(Protocol):
    name: str

    def reset(self) -> None: ...

    def __call__(self, t: float, state: State, ref: Reference, traj: Trajectory | None = None) -> Array:
        """Return the four rotor thrust commands [N]."""
        ...


def integrate_clipped(z: Array, err: Array, dt: float, err_clip: float, z_limit: float) -> Array:
    """Anti-windup integrator: the *error* is saturated before integration and the state is clamped.

    Large transient errors (a commanded step) therefore wind the integrator up
    only slowly, while a persistent offset (e.g. an unmodelled payload) is
    still integrated away at a bounded rate.
    """
    return np.clip(z + dt * np.clip(err, -err_clip, err_clip), -z_limit, z_limit)
