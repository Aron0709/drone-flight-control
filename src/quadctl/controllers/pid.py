"""Cascaded PID: position -> attitude -> body rates -> mixer.

Outer loop (position PID + acceleration feed-forward) produces a desired force
vector; the attitude set-point is the rotation that aligns body-z with that
force at the reference heading (geometric construction, no small-angle
assumption).  The attitude loop is a P controller on the SO(3) error (Lee et al.
2010) producing body-rate set-points; the inner rate loop is PI with
gyroscopic compensation, producing torques that the mixer turns into rotor
thrusts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from quadctl.adaptation import MassEstimator
from quadctl.mixer import Mixer
from quadctl.rotations import Array, attitude_from_thrust_dir, vee
from quadctl.sim import QuadParams, State
from quadctl.trajectory import Reference, Trajectory


def _v(*x: float) -> Array:
    return np.array(x, dtype=np.float64)


@dataclass
class PIDGains:
    kp_pos: Array = field(default_factory=lambda: _v(6.0, 6.0, 12.0))
    kd_pos: Array = field(default_factory=lambda: _v(4.0, 4.0, 7.0))
    ki_pos: Array = field(default_factory=lambda: _v(1.0, 1.0, 1.0))
    i_pos_limit: float = 2.0  # [m/s^2] anti-windup clamp on the integral contribution
    i_err_clip: float = 0.1  # [m] position error is saturated at this before integration (anti-windup)
    max_tilt_deg: float = 35.0
    kp_att: Array = field(default_factory=lambda: _v(12.0, 12.0, 4.0))
    max_rate: Array = field(default_factory=lambda: _v(6.0, 6.0, 3.0))
    kp_rate: Array = field(default_factory=lambda: _v(22.0, 22.0, 12.0))
    ki_rate: Array = field(default_factory=lambda: _v(5.0, 5.0, 2.0))
    i_rate_limit: float = 5.0  # [rad/s^2]


class CascadedPID:
    name = "PID"

    def __init__(self, params: QuadParams, dt: float, gains: PIDGains | None = None, adapt_mass: bool = True) -> None:
        self.p = params
        self.dt = dt
        self.g = gains or PIDGains()
        self.mixer = Mixer(params)
        self.mass_est = MassEstimator(params.mass, dt) if adapt_mass else None
        self.reset()

    def reset(self) -> None:
        if self.mass_est is not None:
            self.mass_est.reset()
        self.i_pos = np.zeros(3)
        self.i_rate = np.zeros(3)

    def __call__(self, t: float, state: State, ref: Reference, traj: Trajectory | None = None) -> Array:
        g, p = self.g, self.p
        r = state.rot
        # ---- position loop -------------------------------------------------
        e_p = ref.pos - state.pos
        e_v = ref.vel - state.vel
        e_int = np.clip(e_p, -g.i_err_clip, g.i_err_clip)  # anti-windup: saturate error before integrating
        self.i_pos = np.clip(self.i_pos + g.ki_pos * e_int * self.dt, -g.i_pos_limit, g.i_pos_limit)
        a_cmd = ref.acc + g.kp_pos * e_p + g.kd_pos * e_v + self.i_pos
        a_cmd[2] = max(a_cmd[2], -0.7 * p.g)  # never command free-fall
        # tilt limit: |a_xy| <= tan(max_tilt) * (g + a_z)
        a_xy_max = np.tan(np.radians(g.max_tilt_deg)) * (p.g + a_cmd[2])
        n = np.linalg.norm(a_cmd[:2])
        if n > a_xy_max:
            a_cmd[:2] *= a_xy_max / n
        mass = self.mass_est.update(state) if self.mass_est is not None else p.mass
        f_world = mass * (a_cmd + np.array([0.0, 0.0, p.g]))
        thrust = float(f_world @ r[:, 2])  # project on current body z
        r_des = attitude_from_thrust_dir(f_world, ref.yaw)
        # ---- attitude loop (SO(3) error) -----------------------------------
        e_r = 0.5 * vee(r_des.T @ r - r.T @ r_des)
        w_des = np.clip(-g.kp_att * e_r, -g.max_rate, g.max_rate)
        # ---- rate loop -----------------------------------------------------
        e_w = w_des - state.omega
        self.i_rate = np.clip(self.i_rate + g.ki_rate * e_w * self.dt, -g.i_rate_limit, g.i_rate_limit)
        alpha = g.kp_rate * e_w + self.i_rate
        j = p.inertia
        torque = j @ alpha + np.cross(state.omega, j @ state.omega)
        return self.mixer.mix(thrust, torque)
