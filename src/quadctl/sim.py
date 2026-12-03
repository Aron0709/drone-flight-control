"""MuJoCo simulation wrapper around the Skydio X2 model from MuJoCo Menagerie.

The vendored ``x2.xml`` models each rotor as a ``motor`` actuator on a site with
``gear = [0 0 1 0 0 ±0.0201]``: the control signal is rotor thrust in newtons
(range 0..13 N) along the body z-axis, and every newton of thrust produces
0.0201 N·m of reaction torque about z (sign alternates per rotor).  Actuators are
ideal (instantaneous) in the original file; here we optionally add a first-order
motor lag through ``MjSpec`` so the controllers face realistic actuator dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import mujoco
import numpy as np

from quadctl.rotations import Array, quat_to_mat

GRAVITY = 9.81


def model_dir() -> Path:
    return Path(str(resources.files("quadctl") / "assets" / "skydio_x2"))


@dataclass(frozen=True)
class Pillar:
    """Vertical cylindrical obstacle standing on the floor."""

    x: float
    y: float
    radius: float = 0.15
    height: float = 3.0


def build_model(
    timestep: float = 0.005,
    motor_tau: float = 0.02,
    yaw_damping: float = 0.0,
    pillars: tuple[Pillar, ...] = (),
) -> mujoco.MjModel:
    """Compile the X2 scene.

    Args:
        timestep: physics step [s]. Menagerie uses 0.01; we use 0.005 (200 Hz control).
        motor_tau: first-order rotor thrust time constant [s]; 0 keeps ideal motors.
        yaw_damping: linear aerodynamic yaw damping [N m s/rad] on the body-z angular
            velocity.  MuJoCo's inertia-box drag gives almost none, so a quad that loses a
            rotor would spin up without bound; real rotors produce a strong yaw drag torque
            when the airframe spins.  Default 0 keeps the original Menagerie dynamics.
        pillars: optional obstacles (collidable cylinders) for cluttered-space scenarios.
    """
    spec = mujoco.MjSpec.from_file(str(model_dir() / "scene.xml"))
    spec.option.timestep = timestep
    if motor_tau > 0:
        for act in spec.actuators:
            act.dyntype = mujoco.mjtDyn.mjDYN_FILTEREXACT
            act.dynprm[0] = motor_tau
            act.actlimited = mujoco.mjtLimited.mjLIMITED_FALSE
    for i, pl in enumerate(pillars):
        g = spec.worldbody.add_geom()
        g.name = f"pillar{i}"
        g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        g.size = [pl.radius, pl.height / 2, 0.0]
        g.pos = [pl.x, pl.y, pl.height / 2]
        g.rgba = [0.75, 0.55, 0.35, 1.0]
    model = spec.compile()
    if yaw_damping > 0:
        # free-joint angular dofs are expressed in the body frame: dof 5 is body-z
        model.dof_damping[5] = yaw_damping
    return model


@dataclass(frozen=True)
class QuadParams:
    """Physical parameters *the controller believes in* (extracted from the nominal model)."""

    mass: float
    inertia: Array  # 3x3, body frame, about CoM
    alloc: Array  # 4x4: [T, tau_x, tau_y, tau_z] = alloc @ f
    f_min: float
    f_max: float
    g: float = GRAVITY

    @property
    def hover_thrust(self) -> float:
        return self.mass * self.g / 4.0

    @staticmethod
    def from_model(model: mujoco.MjModel) -> QuadParams:
        bid = model.body("x2").id
        mass = float(model.body_mass[bid])
        r9 = np.zeros(9)
        mujoco.mju_quat2Mat(r9, model.body_iquat[bid])
        r = r9.reshape(3, 3)
        inertia = r @ np.diag(model.body_inertia[bid]) @ r.T
        com = model.body_ipos[bid]
        alloc = np.zeros((4, model.nu))
        for i in range(model.nu):
            sid = model.actuator_trnid[i, 0]
            p = model.site_pos[sid] - com
            gear = model.actuator_gear[i]
            force = gear[:3]
            torque = np.cross(p, force) + gear[3:6]
            alloc[0, i] = force[2]
            alloc[1:, i] = torque
        lo, hi = model.actuator_ctrlrange[0]
        return QuadParams(mass=mass, inertia=inertia, alloc=alloc, f_min=float(lo), f_max=float(hi))


@dataclass
class State:
    pos: Array  # world [m]
    quat: Array  # body->world, wxyz
    vel: Array  # world [m/s]
    omega: Array  # body [rad/s]
    act: Array = field(default_factory=lambda: np.zeros(4))  # rotor thrust state [N]
    accel_z: float = float("nan")  # accelerometer specific force along body z [m/s^2]

    @property
    def rot(self) -> Array:
        return quat_to_mat(self.quat)

    def copy(self) -> State:
        return State(self.pos.copy(), self.quat.copy(), self.vel.copy(), self.omega.copy(), self.act.copy(), self.accel_z)


@dataclass
class Gust:
    """1-cosine wind gust applied as an external world-frame force on the body CoM."""

    t_start: float
    duration: float
    force: Array  # peak world-frame force [N]

    def at(self, t: float) -> Array:
        if t < self.t_start or t > self.t_start + self.duration:
            return np.zeros(3)
        s = (t - self.t_start) / self.duration
        return np.asarray(self.force) * 0.5 * (1.0 - np.cos(2.0 * np.pi * s))


class QuadSim:
    """Thin stateful wrapper: set state, apply rotor commands + disturbances, step."""

    def __init__(
        self,
        timestep: float = 0.005,
        motor_tau: float = 0.02,
        yaw_damping: float = 0.0,
        pillars: tuple[Pillar, ...] = (),
    ) -> None:
        self.model = build_model(timestep, motor_tau, yaw_damping, pillars)
        self.pillars = pillars
        self.pillar_geoms = {self.model.geom(f"pillar{i}").id for i in range(len(pillars))}
        self.failed_rotors: set[int] = set()
        self.data = mujoco.MjData(self.model)
        self.body_id = self.model.body("x2").id
        self._nominal_mass = float(self.model.body_mass[self.body_id])
        self._nominal_inertia = self.model.body_inertia[self.body_id].copy()
        self.nominal = QuadParams.from_model(self.model)
        self.gusts: list[Gust] = []
        self.const_wind = np.zeros(3)
        self.reset()

    @property
    def dt(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def t(self) -> float:
        return float(self.data.time)

    def set_mass_scale(self, scale: float) -> None:
        """Scale true mass and inertia (e.g. an unmodelled payload); controllers keep nominal values."""
        self.model.body_mass[self.body_id] = self._nominal_mass * scale
        self.model.body_inertia[self.body_id] = self._nominal_inertia * scale

    def fail_rotor(self, i: int) -> None:
        """Rotor ``i`` stops producing thrust (its command is forced to 0; thrust decays with the motor lag)."""
        self.failed_rotors.add(i)

    def hit_obstacle(self) -> bool:
        """True if any contact involves one of the pillars."""
        d = self.data
        for k in range(d.ncon):
            c = d.contact[k]
            if c.geom1 in self.pillar_geoms or c.geom2 in self.pillar_geoms:
                return True
        return False

    def reset(self, pos: Array | None = None, yaw: float = 0.0) -> None:
        self.failed_rotors = set()
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = np.array([0.0, 0.0, 1.0]) if pos is None else pos
        self.data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        hover = self.nominal.hover_thrust
        self.data.ctrl[:] = hover
        if self.model.na:
            self.data.act[:] = hover
        mujoco.mj_forward(self.model, self.data)

    def state(self) -> State:
        d = self.data
        act = d.act.copy() if self.model.na else d.ctrl.copy()
        acc_z = float(d.sensor("body_linacc").data[2])
        return State(d.qpos[:3].copy(), d.qpos[3:7].copy(), d.qvel[:3].copy(), d.qvel[3:6].copy(), act, acc_z)

    def sensors(self) -> dict[str, Array]:
        """Raw (noise-free) MuJoCo IMU readings: body gyro [rad/s] and specific force [m/s^2]."""
        return {
            "gyro": self.data.sensor("body_gyro").data.copy(),
            "accel": self.data.sensor("body_linacc").data.copy(),
        }

    def external_force(self, t: float) -> Array:
        f = self.const_wind.copy()
        for g in self.gusts:
            f += g.at(t)
        return f

    def step(self, rotor_cmd: Array) -> None:
        lo, hi = self.nominal.f_min, self.nominal.f_max
        self.data.ctrl[:] = np.clip(rotor_cmd, lo, hi)
        for i in self.failed_rotors:
            self.data.ctrl[i] = 0.0
        self.data.xfrc_applied[self.body_id, :3] = self.external_force(self.t)
        mujoco.mj_step(self.model, self.data)
