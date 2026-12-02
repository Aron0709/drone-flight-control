"""Small quaternion / rotation helpers (MuJoCo convention: q = [w, x, y, z])."""

from __future__ import annotations

import mujoco
import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def quat_to_mat(q: Array) -> Array:
    """Rotation matrix R (body -> world) from a unit quaternion."""
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, np.asarray(q, dtype=np.float64))
    return r.reshape(3, 3)


def mat_to_quat(r: Array) -> Array:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(r, dtype=np.float64).reshape(9))
    return q


def quat_mul(a: Array, b: Array) -> Array:
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    return out


def quat_sub(qa: Array, qb: Array) -> Array:
    """Rotation vector v (expressed in qb's frame) such that qb * exp(v) = qa.

    This is exactly the tangent-space difference MuJoCo uses for free-joint
    orientations, so it matches the state convention of ``mjd_transitionFD``.
    """
    out = np.zeros(3)
    mujoco.mju_subQuat(out, np.asarray(qa, dtype=np.float64), np.asarray(qb, dtype=np.float64))
    return out


def quat_integrate(q: Array, omega_body: Array, dt: float) -> Array:
    out = np.array(q, dtype=np.float64)
    mujoco.mju_quatIntegrate(out, np.asarray(omega_body, dtype=np.float64), dt)
    mujoco.mju_normalize4(out)
    return out


def yaw_of(q: Array) -> float:
    r = quat_to_mat(q)
    return float(np.arctan2(r[1, 0], r[0, 0]))


def rot_z(psi: float) -> Array:
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_from_yaw(psi: float) -> Array:
    return np.array([np.cos(psi / 2), 0.0, 0.0, np.sin(psi / 2)])


def vee(m: Array) -> Array:
    return np.array([m[2, 1], m[0, 2], m[1, 0]])


def attitude_from_thrust_dir(thrust_world: Array, yaw: float) -> Array:
    """Desired rotation matrix whose body z-axis is along ``thrust_world`` with heading ``yaw``.

    Standard differential-flatness construction (Mellinger & Kumar 2011).
    """
    zb = thrust_world / max(np.linalg.norm(thrust_world), 1e-9)
    xc = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    yb = np.cross(zb, xc)
    yb /= max(np.linalg.norm(yb), 1e-9)
    xb = np.cross(yb, zb)
    return np.column_stack([xb, yb, zb])
