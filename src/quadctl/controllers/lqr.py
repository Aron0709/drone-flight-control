"""LQR (with integral action) on the linearised hover model.

Yaw handling: the hover dynamics are invariant to a rotation about the world
z-axis (gravity is yaw-symmetric and the drag model is body-fixed), so a single
gain matrix computed at yaw = 0 is valid at *any* heading provided the
position/velocity errors are expressed in the reference heading frame.  The
attitude error is the MuJoCo tangent-space difference to the reference
attitude, which already lives in that frame.  This is equivalent to exact gain
scheduling over yaw with zero extra storage.

Reference feed-forward: for a trajectory with acceleration ``a_ref`` the
equilibrium attitude is the one aligning thrust with ``a_ref + g`` and the
equilibrium rotor command is ``m |a_ref + g| / 4``; the LQR regulates the
deviation from that (differential-flatness feed-forward, same as the PID).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_discrete_are

from quadctl.adaptation import MassEstimator
from quadctl.controllers.base import integrate_clipped
from quadctl.linearize import NX, linearize_mujoco
from quadctl.rotations import Array, attitude_from_thrust_dir, mat_to_quat, quat_sub, rot_z
from quadctl.sim import QuadParams, State
from quadctl.trajectory import Reference, Trajectory


def _v(*x: float) -> Array:
    return np.array(x, dtype=np.float64)


@dataclass
class LQRWeights:
    pos: Array = field(default_factory=lambda: _v(300.0, 300.0, 390.0))
    att: Array = field(default_factory=lambda: _v(2.0, 2.0, 4.0))
    vel: Array = field(default_factory=lambda: _v(30.0, 30.0, 30.0))
    rate: Array = field(default_factory=lambda: _v(0.2, 0.2, 0.2))
    act: float = 0.0
    integ: Array = field(default_factory=lambda: _v(10.0, 10.0, 20.0))
    r: float = 0.3

    def q_matrix(self, integral: bool) -> Array:
        diag = np.concatenate([self.pos, self.att, self.vel, self.rate, np.full(4, self.act)])
        if integral:
            diag = np.concatenate([diag, self.integ])
        return np.diag(diag)


def augment_integral(a: Array, b: Array, dt: float) -> tuple[Array, Array]:
    """Append z_{k+1} = z_k + dt * dp_k (integral of position error)."""
    n = a.shape[0]
    aa = np.zeros((n + 3, n + 3))
    aa[:n, :n] = a
    aa[n:, :3] = dt * np.eye(3)
    aa[n:, n:] = np.eye(3)
    ba = np.vstack([b, np.zeros((3, b.shape[1]))])
    return aa, ba


def dlqr(a: Array, b: Array, q: Array, r: Array) -> tuple[Array, Array]:
    p = solve_discrete_are(a, b, q, r)
    k = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
    return k, p


def feedforward(params: QuadParams, ref: Reference, mass: float | None = None) -> tuple[Array, Array]:
    """Equilibrium attitude (quaternion) and per-rotor thrust for the reference acceleration."""
    f = (params.mass if mass is None else mass) * (ref.acc + np.array([0.0, 0.0, params.g]))
    q_ref = mat_to_quat(attitude_from_thrust_dir(f, ref.yaw))
    u_ref = np.full(4, np.linalg.norm(f) / 4.0)
    return q_ref, u_ref


def error_state(state: State, ref: Reference, q_ref: Array, u_ref: Array, yaw_frame: bool = True) -> Array:
    """16-dim tangent-space error expressed in the reference heading frame.

    With ``yaw_frame=False`` position/velocity errors stay in the world frame
    (the naive approach, only correct at yaw = 0; kept for the ablation study).
    """
    rz = rot_z(ref.yaw) if yaw_frame else np.eye(3)
    x = np.zeros(NX)
    x[0:3] = rz.T @ (state.pos - ref.pos)
    x[3:6] = quat_sub(state.quat, q_ref)
    x[6:9] = rz.T @ (state.vel - ref.vel)
    x[9:12] = state.omega
    x[12:16] = state.act - u_ref
    return x


class LQRController:
    def __init__(
        self,
        params: QuadParams,
        dt: float,
        motor_tau: float = 0.02,
        weights: LQRWeights | None = None,
        integral: bool = True,
        i_limit: float = 1.0,
        i_err_clip: float = 0.1,
        yaw_frame: bool = True,
        adapt_mass: bool = True,
    ) -> None:
        self.p = params
        self.mass_est = MassEstimator(params.mass, dt) if adapt_mass else None
        self.yaw_frame = yaw_frame
        self.dt = dt
        self.integral = integral
        self.i_limit = i_limit
        self.i_err_clip = i_err_clip
        self.name = "LQR+I" if integral else "LQR"
        self.w = weights or LQRWeights()
        a, b = linearize_mujoco(dt, motor_tau)
        if integral:
            a, b = augment_integral(a, b, dt)
        self.a, self.b = a, b
        self.k, self.pmat = dlqr(a, b, self.w.q_matrix(integral), self.w.r * np.eye(4))
        self.reset()

    def reset(self) -> None:
        self.z_world = np.zeros(3)
        if self.mass_est is not None:
            self.mass_est.reset()

    def closed_loop_eigs(self) -> NDArray[np.complex128]:
        return np.asarray(np.linalg.eigvals(self.a - self.b @ self.k), dtype=np.complex128)

    def __call__(self, t: float, state: State, ref: Reference, traj: Trajectory | None = None) -> Array:
        mass = self.mass_est.update(state) if self.mass_est is not None else None
        q_ref, u_ref = feedforward(self.p, ref, mass)
        x = error_state(state, ref, q_ref, u_ref, self.yaw_frame)
        if self.integral:
            e = state.pos - ref.pos
            self.z_world = integrate_clipped(self.z_world, e, self.dt, self.i_err_clip, self.i_limit)
            rz = rot_z(ref.yaw) if self.yaw_frame else np.eye(3)
            x = np.concatenate([x, rz.T @ self.z_world])
        u = u_ref - self.k @ x
        return np.clip(u, self.p.f_min, self.p.f_max)
