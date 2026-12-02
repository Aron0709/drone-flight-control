"""Linear MPC with reference preview, rotor-limit constraints and integral action.

Prediction model: the same MuJoCo finite-difference hover model the LQR uses,
augmented with an integral-of-position-error state and lifted from the 200 Hz
physics step to a 50 Hz MPC step (exact zero-order-hold lift).  The QP is
*condensed* (states eliminated, only the 4N rotor commands remain as decision
variables, box-constrained), set up once in OSQP and re-solved warm-started
every ``k_lift`` physics steps with only the linear cost term updated; the
first input is held in between.

Unlike the LQR, MPC sees the *future* reference over its horizon (preview) and
enforces 0 <= f_i <= f_max explicitly instead of clipping after the fact.
"""

from __future__ import annotations

import numpy as np
import osqp
from scipy import sparse

from quadctl.adaptation import MassEstimator
from quadctl.controllers.base import integrate_clipped
from quadctl.controllers.lqr import LQRWeights, augment_integral, dlqr, feedforward
from quadctl.linearize import lift, linearize_mujoco
from quadctl.rotations import Array, quat_from_yaw, quat_sub, rot_z
from quadctl.sim import QuadParams, State
from quadctl.trajectory import Reference, Trajectory


class MPCController:
    name = "MPC"

    def __init__(
        self,
        params: QuadParams,
        dt: float,
        motor_tau: float = 0.02,
        horizon: int = 25,
        k_lift: int = 4,
        weights: LQRWeights | None = None,
        i_limit: float = 1.0,
        i_err_clip: float = 0.1,
        adapt_mass: bool = True,
        preview: bool = True,
    ) -> None:
        self.p = params
        self.preview = preview
        if not preview:
            self.name = "MPC (no preview)"
        self.mass_est = MassEstimator(params.mass, dt) if adapt_mass else None
        self.mass: float | None = None
        self.dt = dt
        self.k_lift = k_lift
        self.dtm = dt * k_lift
        self.n = horizon
        self.i_limit, self.i_err_clip = i_limit, i_err_clip
        w = weights or LQRWeights()
        a, b = linearize_mujoco(dt, motor_tau)
        a, b = augment_integral(a, b, dt)
        a, b = lift(a, b, k_lift)
        self.a, self.b = a, b
        nx = a.shape[0]
        q = w.q_matrix(True)
        _, pterm = dlqr(a, b, q, w.r * np.eye(4))
        self.uh = params.hover_thrust

        # ---- condensed QP:  X = Phi x0 + Gam U + Psi c  ----------------------
        n = horizon
        phi = np.zeros((nx * n, nx))
        gam = np.zeros((nx * n, 4 * n))
        psi = np.zeros((nx * n, nx * n))
        ak = np.eye(nx)
        apow = [np.eye(nx)]
        for _ in range(n):
            apow.append(a @ apow[-1])
        for k in range(1, n + 1):
            ak = apow[k]
            phi[(k - 1) * nx : k * nx] = ak
            for j in range(k):
                gam[(k - 1) * nx : k * nx, 4 * j : 4 * j + 4] = apow[k - 1 - j] @ b
                psi[(k - 1) * nx : k * nx, nx * j : nx * j + nx] = apow[k - 1 - j]
        qbar = np.kron(np.eye(n), q)
        qbar[-nx:, -nx:] = pterm
        rbar = w.r * np.eye(4 * n)
        h = gam.T @ qbar @ gam + rbar
        self.phi, self.gam, self.psi, self.qbar, self.rbar = phi, gam, psi, qbar, rbar
        self.gtq = gam.T @ qbar
        self.qp = osqp.OSQP()
        self.qp.setup(
            P=sparse.csc_matrix(np.triu(2 * h)),
            q=np.zeros(4 * n),
            A=sparse.identity(4 * n, format="csc"),
            l=np.full(4 * n, params.f_min - self.uh),
            u=np.full(4 * n, params.f_max - self.uh),
            verbose=False,
            warm_starting=True,
            eps_abs=1e-5,
            eps_rel=1e-5,
            polishing=False,
        )
        self.nx = nx
        self.reset()

    def reset(self) -> None:
        self.z_world = np.zeros(3)
        if self.mass_est is not None:
            self.mass_est.reset()
        self.u_hold = np.full(4, self.uh)
        self.step_count = 0
        self.last_status = "init"

    def _solve(self, t: float, state: State, ref: Reference, traj: Trajectory | None) -> Array:
        rz = rot_z(ref.yaw)
        q_psi = quat_from_yaw(ref.yaw)
        nx = self.nx
        x0 = np.zeros(nx)
        x0[0:3] = rz.T @ (state.pos - ref.pos)
        x0[3:6] = quat_sub(state.quat, q_psi)
        x0[6:9] = rz.T @ state.vel
        x0[9:12] = state.omega
        # Linearisation point for the rotor states: hover thrust of the *estimated* mass,
        # so the equilibrium the QP sees is consistent with the adapted feed-forward.
        u0 = self.uh if self.mass is None else self.mass * self.p.g / 4.0
        x0[12:16] = state.act - u0
        x0[16:19] = rz.T @ self.z_world
        xref = np.zeros((nx, self.n + 1))
        uref = np.zeros((4, self.n))
        c = np.zeros((nx, self.n))
        for k in range(self.n + 1):
            rk = traj(t + k * self.dtm) if (traj is not None and self.preview) else ref
            q_ff, u_ff = feedforward(self.p, rk, self.mass)
            xref[0:3, k] = rz.T @ (rk.pos - ref.pos)
            xref[3:6, k] = quat_sub(q_ff, q_psi)
            xref[6:9, k] = rz.T @ rk.vel
            xref[12:16, k] = u_ff - u0
            if k < self.n:
                uref[:, k] = u_ff - u0
                c[16:19, k] = -self.dtm * xref[0:3, k]
        d = self.phi @ x0 + self.psi @ c.T.reshape(-1)
        grad = self.gtq @ (d - xref[:, 1:].T.reshape(-1)) - self.rbar @ uref.T.reshape(-1)
        nu = 4 * self.n
        self.qp.update(q=2 * grad, l=np.full(nu, self.p.f_min - u0), u=np.full(nu, self.p.f_max - u0))
        res = self.qp.solve(raise_error=False)
        self.last_status = str(res.info.status)
        self.last_iters = int(res.info.iter)
        if res.x is None or not np.all(np.isfinite(res.x)):
            return self.u_hold  # solver failure: hold previous command
        return np.asarray(res.x[:4]) + u0

    def __call__(self, t: float, state: State, ref: Reference, traj: Trajectory | None = None) -> Array:
        self.mass = self.mass_est.update(state) if self.mass_est is not None else None
        e = state.pos - ref.pos
        self.z_world = integrate_clipped(self.z_world, e, self.dt, self.i_err_clip, self.i_limit)
        if self.step_count % self.k_lift == 0:
            self.u_hold = np.clip(self._solve(t, state, ref, traj), self.p.f_min, self.p.f_max)
        self.step_count += 1
        return self.u_hold
