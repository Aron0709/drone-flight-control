"""Hover linearisation of the MuJoCo model.

Two independent routes, cross-checked in the tests:

* :func:`linearize_mujoco` - finite differences of the *full* MuJoCo step
  (``mjd_transitionFD``), including aerodynamic drag from the model's fluid
  parameters and the first-order motor lag.
* :func:`linearize_analytic` - the textbook rigid-body model derived by hand.

State (tangent space, 16-dim, MuJoCo convention)::

    x = [dp (world, 3), dtheta (body rotation vector, 3), v (world, 3),
         omega (body, 3), rotor thrust states (4)]
"""

from __future__ import annotations

import mujoco
import numpy as np

from quadctl.rotations import Array
from quadctl.sim import QuadParams, build_model

NX = 16
NU = 4


def linearize_mujoco(timestep: float = 0.005, motor_tau: float = 0.02, eps: float = 1e-6) -> tuple[Array, Array]:
    """Discrete-time (A, B) at hover from MuJoCo finite differences."""
    model = build_model(timestep, motor_tau)
    data = mujoco.MjData(model)
    params = QuadParams.from_model(model)
    data.qpos[:3] = [0.0, 0.0, 1.0]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.ctrl[:] = params.hover_thrust
    if model.na:
        data.act[:] = params.hover_thrust
    mujoco.mj_forward(model, data)
    nx = 2 * model.nv + model.na
    a = np.zeros((nx, nx))
    b = np.zeros((nx, model.nu))
    mujoco.mjd_transitionFD(model, data, eps, True, a, b, None, None)
    if model.na == 0:  # pad an (instantaneous) actuator block so shapes are uniform
        a2 = np.zeros((NX, NX))
        b2 = np.zeros((NX, NU))
        a2[:12, :12] = a
        a2[:12, 12:] = b
        b2[12:, :] = np.eye(4)
        return a2, b2
    return a, b


def linearize_analytic(params: QuadParams, timestep: float, motor_tau: float) -> tuple[Array, Array]:
    """Hand-derived hover model, discretised with a matrix exponential (ZOH).

    Continuous dynamics around hover (R = I, f_i = mg/4)::

        dp/dt     = v
        dtheta/dt = omega
        dv/dt     = g * [ theta_y, -theta_x, 0 ] + e_z * (1/m) * sum(df_i)
        domega/dt = J^-1 * M_tau * df          (M_tau = rows 2..4 of the allocation)
        dfi/dt    = (u_i - f_i) / tau
    """
    from scipy.linalg import expm

    ac = np.zeros((NX, NX))
    bc = np.zeros((NX, NU))
    ac[0:3, 6:9] = np.eye(3)
    ac[3:6, 9:12] = np.eye(3)
    g = params.g
    ac[6, 4] = g  # small pitch (about +y) tilts thrust towards +x
    ac[7, 3] = -g  # small roll (about +x) tilts thrust towards -y
    ac[8, 12:16] = 1.0 / params.mass
    ac[9:12, 12:16] = np.linalg.solve(params.inertia, params.alloc[1:4, :])
    ac[12:16, 12:16] = -np.eye(4) / motor_tau
    bc[12:16, :] = np.eye(4) / motor_tau
    m = np.zeros((NX + NU, NX + NU))
    m[:NX, :NX] = ac
    m[:NX, NX:] = bc
    em = expm(m * timestep)
    return em[:NX, :NX], em[:NX, NX:]


def lift(a: Array, b: Array, k: int) -> tuple[Array, Array]:
    """Exact k-step zero-order-hold lift of a discrete system (for slower MPC sampling)."""
    ak = np.eye(a.shape[0])
    bk = np.zeros_like(b)
    for _ in range(k):
        bk = a @ bk + b
        ak = a @ ak
    return ak, bk
