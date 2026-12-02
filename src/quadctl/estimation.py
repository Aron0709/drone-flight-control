"""Sensor models and an error-state EKF (ESKF) for attitude/position estimation.

Sensors (all corrupted with zero-mean Gaussian noise; gyro also has a constant bias):

* IMU at the physics rate (200 Hz): MuJoCo ``gyro`` [rad/s] and
  ``accelerometer`` (specific force, reads +g at rest) [m/s^2].
* Position fix (e.g. RTK-GNSS / vision) at 50 Hz [m].
* Heading (magnetometer) at 50 Hz [rad].

The ESKF propagates a nominal state (p, v, q, b_g) with the IMU and keeps a
12-dim error covariance over (dp, dv, dtheta, db_g).  Roll and pitch become
observable through the position fixes (a tilt error makes the IMU-integrated
velocity drift sideways), which avoids the classic multirotor pitfall of
"accelerometer = gravity" complementary filters: in flight a quadrotor's
accelerometer measures thrust along body z, not gravity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from quadctl.rotations import Array, quat_integrate, quat_to_mat, yaw_of
from quadctl.sim import GRAVITY, QuadSim, State


@dataclass
class SensorNoise:
    gyro_std: float = 0.005  # rad/s per sample
    gyro_bias_std: float = 0.02  # rad/s, constant per run
    accel_std: float = 0.1  # m/s^2 per sample
    pos_std: float = 0.03  # m
    yaw_std: float = 0.02  # rad
    pos_rate_hz: float = 50.0


class Estimator(Protocol):
    def reset(self, truth: State) -> None: ...

    def update(self, sim: QuadSim) -> State: ...


def _skew(v: Array) -> Array:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


class ESKF:
    """Error-state EKF: IMU prediction, position + heading correction."""

    def __init__(self, noise: SensorNoise | None = None, seed: int = 0, motor_tau: float = 0.02) -> None:
        self.noise = noise or SensorNoise()
        self.seed = seed
        self.motor_tau = motor_tau

    def reset(self, truth: State) -> None:
        self.rng = np.random.default_rng(self.seed)
        n = self.noise
        self.gyro_bias = self.rng.normal(0.0, n.gyro_bias_std, 3)
        # initialise near truth (as after a ground alignment) with small errors
        self.p = truth.pos + self.rng.normal(0, n.pos_std, 3)
        self.v = truth.vel.copy()
        self.q = truth.quat.copy()
        self.bg = np.zeros(3)
        self.act = truth.act.copy()
        self.omega = truth.omega.copy()
        self.P = np.diag(np.r_[np.full(3, n.pos_std**2), np.full(3, 0.01), np.full(3, 0.02**2), np.full(3, n.gyro_bias_std**2)])
        self.k = 0
        self._next_fix = 0.0

    # ---- sensor simulation -------------------------------------------------
    def _imu(self, sim: QuadSim) -> tuple[Array, Array]:
        s = sim.sensors()
        n = self.noise
        gyro = s["gyro"] + self.gyro_bias + self.rng.normal(0, n.gyro_std, 3)
        acc = s["accel"] + self.rng.normal(0, n.accel_std, 3)
        return gyro, acc

    # ---- filter ------------------------------------------------------------
    def _predict(self, gyro: Array, acc: Array, dt: float) -> None:
        n = self.noise
        r = quat_to_mat(self.q)
        w = gyro - self.bg
        a = r @ acc - np.array([0.0, 0.0, GRAVITY])
        self.p = self.p + self.v * dt + 0.5 * a * dt * dt
        self.v = self.v + a * dt
        self.q = quat_integrate(self.q, w, dt)
        f = np.eye(12)
        f[0:3, 3:6] = np.eye(3) * dt
        f[3:6, 6:9] = -r @ _skew(acc) * dt
        f[6:9, 6:9] = np.eye(3) - _skew(w) * dt
        f[6:9, 9:12] = -np.eye(3) * dt
        qd = np.diag(
            np.r_[
                np.full(3, 1e-8),
                np.full(3, (n.accel_std * dt) ** 2 * 4),
                np.full(3, (n.gyro_std * dt) ** 2 * 4),
                np.full(3, 1e-10),
            ]
        )
        self.P = f @ self.P @ f.T + qd
        self.omega = w

    def _correct(self, h: Array, resid: Array, rvar: Array) -> None:
        s = h @ self.P @ h.T + np.diag(rvar)
        k = np.linalg.solve(s, h @ self.P).T
        dx = k @ resid
        self.P = (np.eye(12) - k @ h) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        self.p += dx[0:3]
        self.v += dx[3:6]
        self.q = quat_integrate(self.q, dx[6:9], 1.0)
        self.bg += dx[9:12]

    def update(self, sim: QuadSim) -> State:
        dt = sim.dt
        n = self.noise
        truth = sim.state()
        if self.k > 0:
            gyro, acc = self._imu(sim)
            self._predict(gyro, acc, dt)
            self.accel_z = float(acc[2])
        else:
            self.accel_z = truth.accel_z
        self.k += 1
        if sim.t + 1e-9 >= self._next_fix:
            self._next_fix += 1.0 / n.pos_rate_hz
            z_p = truth.pos + self.rng.normal(0, n.pos_std, 3)
            h = np.zeros((3, 12))
            h[:, 0:3] = np.eye(3)
            self._correct(h, z_p - self.p, np.full(3, n.pos_std**2))
            z_yaw = yaw_of(truth.quat) + self.rng.normal(0, n.yaw_std)
            hy = np.zeros((1, 12))
            hy[0, 6:9] = quat_to_mat(self.q)[2, :]
            resid = np.array([np.arctan2(np.sin(z_yaw - yaw_of(self.q)), np.cos(z_yaw - yaw_of(self.q)))])
            self._correct(hy, resid, np.array([n.yaw_std**2]))
        # rotor thrust is not measured: propagate the known first-order motor model from the last command
        alpha = 1.0 - np.exp(-dt / self.motor_tau) if self.motor_tau > 0 else 1.0
        self.act = self.act + alpha * (sim.data.ctrl - self.act)
        return State(self.p.copy(), self.q.copy(), self.v.copy(), self.omega.copy(), self.act.copy(), self.accel_z)


class ComplementaryFilter(ESKF):
    """Baseline: Mahony-style complementary attitude filter + fixed-gain position observer.

    The attitude correction assumes the accelerometer measures gravity, which
    is the textbook approach for hand-held IMUs but is wrong for a multirotor
    in flight (the accelerometer sees thrust/m along body z, regardless of
    tilt).  Kept as a baseline to quantify that error against the ESKF.
    """

    def __init__(
        self, noise: SensorNoise | None = None, seed: int = 0, motor_tau: float = 0.02, kp: float = 1.0, ki: float = 0.05
    ) -> None:
        super().__init__(noise, seed, motor_tau)
        self.kp, self.ki = kp, ki

    def _predict(self, gyro: Array, acc: Array, dt: float) -> None:
        r = quat_to_mat(self.q)
        v_meas = acc / max(np.linalg.norm(acc), 1e-6)
        v_pred = r.T @ np.array([0.0, 0.0, 1.0])
        e = np.cross(v_meas, v_pred)
        self.bg = self.bg - self.ki * e * dt
        w = gyro - self.bg
        self.omega = w
        self.q = quat_integrate(self.q, w + self.kp * e, dt)
        a = r @ acc - np.array([0.0, 0.0, GRAVITY])
        self.p = self.p + self.v * dt + 0.5 * a * dt * dt
        self.v = self.v + a * dt

    def _correct(self, h: Array, resid: Array, rvar: Array) -> None:
        if h.shape[0] == 3:  # position fix: fixed-gain (alpha-beta) correction
            self.p += 0.3 * resid
            self.v += 2.0 * resid
        else:  # heading: rotate about world z
            dq_axis = quat_to_mat(self.q).T @ np.array([0.0, 0.0, 1.0])
            self.q = quat_integrate(self.q, dq_axis * 0.2 * float(resid[0]), 1.0)
