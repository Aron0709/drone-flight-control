"""Render a GIF of the X2 flying the figure-8 with its trail and the reference path.

python -m quadctl.render --controller MPC --out media/figure8.gif
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np
from numpy.typing import NDArray

from quadctl.controllers.base import Controller
from quadctl.controllers.lqr import LQRController
from quadctl.controllers.mpc import MPCController
from quadctl.controllers.pid import CascadedPID
from quadctl.rotations import Array
from quadctl.sim import Gust, QuadSim
from quadctl.trajectory import Figure8

if TYPE_CHECKING:
    from PIL import Image


def _add_line(scene: mujoco.MjvScene, a: Array, b: Array, rgba: Array, width: float) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), rgba.astype(np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, a, b)
    scene.ngeom += 1


def render_figure8(
    controller: str = "MPC",
    out: Path = Path("media/figure8.gif"),
    duration: float = 12.0,
    fps: int = 15,
    width: int = 560,
    height: int = 400,
    gust: bool = True,
) -> Path:
    from PIL import Image, ImageDraw

    sim = QuadSim()
    center = np.array([0.0, 0.0, 1.5])
    traj = Figure8(center)
    makers: dict[str, Callable[[], Controller]] = {
        "PID": lambda: CascadedPID(sim.nominal, sim.dt),
        "LQR": lambda: LQRController(sim.nominal, sim.dt),
        "MPC": lambda: MPCController(sim.nominal, sim.dt),
    }
    ctrl = makers[controller]()
    sim.reset(center)
    if gust:
        sim.gusts = [Gust(t_start=7.0, duration=0.6, force=np.array([0.0, 6.0, 0.0]))]
    ctrl.reset()
    # coarser floor checker: compresses far better in a GIF
    sim.model.mat_texrepeat[sim.model.material("groundplane").id] = [1.0, 1.0]
    sim.model.mat_reflectance[sim.model.material("groundplane").id] = 0.0
    sim.model.vis.global_.offwidth = max(sim.model.vis.global_.offwidth, width)
    sim.model.vis.global_.offheight = max(sim.model.vis.global_.offheight, height)
    renderer = mujoco.Renderer(sim.model, height=height, width=width, max_geom=3000)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = center + np.array([0.0, 0.0, -0.2])
    cam.distance = 4.0
    cam.azimuth = -125.0
    cam.elevation = -28.0
    ref_pts = np.array([traj(t).pos for t in np.linspace(2.0, 10.0, 160)])
    trail: list[Array] = []
    frames = []
    steps_per_frame = int(round(1.0 / (fps * sim.dt)))
    n = int(duration / sim.dt)
    for k in range(n):
        t = sim.t
        st = sim.state()
        ref = traj(t)
        u = ctrl(t, st, ref, traj)
        sim.step(u)
        if k % 5 == 0:
            trail.append(st.pos + np.array([0.0, 0.0, 0.05]))
            trail = trail[-240:]
        if k % steps_per_frame == 0:
            renderer.update_scene(sim.data, cam)
            sc = renderer.scene
            for a, b in zip(ref_pts[:-1], ref_pts[1:]):
                _add_line(sc, a, b, np.array([1.0, 1.0, 1.0, 0.35]), 0.006)
            for i, (a, b) in enumerate(zip(trail[:-1], trail[1:])):
                alpha = 0.25 + 0.75 * (i / max(len(trail) - 1, 1))
                _add_line(sc, a, b, np.array([1.0, 0.55, 0.1, alpha]), 0.012)
            fext = sim.external_force(t)
            if np.linalg.norm(fext) > 0.5 and sc.ngeom < sc.maxgeom:  # gust arrow (0.12 m per N)
                g = sc.geoms[sc.ngeom]
                mujoco.mjv_initGeom(
                    g,
                    mujoco.mjtGeom.mjGEOM_ARROW,
                    np.zeros(3),
                    np.zeros(3),
                    np.zeros(9),
                    np.array([0.9, 0.2, 0.2, 1.0], np.float32),
                )
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.03, st.pos - 0.12 * fext, st.pos)
                sc.ngeom += 1
            img = Image.fromarray(renderer.render())
            d = ImageDraw.Draw(img)
            err = np.linalg.norm(st.pos - ref.pos) * 100
            label = f"{controller}  t={t:4.1f}s  error={err:4.1f} cm"
            if np.linalg.norm(fext) > 0.5:
                label += f"   GUST {np.linalg.norm(fext):.1f} N"
            d.rectangle([0, 0, width, 22], fill=(15, 20, 30))
            d.text((8, 5), label, fill=(240, 240, 240))
            d.text((width - 210, 5), "orange: flown  white: reference", fill=(200, 200, 200))
            frames.append(img.convert("RGB"))
    renderer.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    # one global adaptive palette, no dithering -> small GIF without flicker
    pal = frames[len(frames) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(out, save_all=True, append_images=q[1:], duration=int(1000 / fps), loop=0, optimize=True)
    frames[len(frames) * 2 // 3].save(out.with_name(out.stem + "_frame.png"))
    return out


def _add_sphere(scene: mujoco.MjvScene, pos: Array, radius: float, rgba: Array) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    size = np.array([radius, radius, radius])
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, size, pos, np.eye(3).ravel(), rgba.astype(np.float32))
    scene.ngeom += 1


def render_rotor_failure(
    out: Path = Path("media/rotor_failure.gif"),
    rotor: int = 0,
    t_fail: float | None = None,
    fps: int = 10,
    width: int = 460,
    height: int = 340,
) -> Path:
    """Side-by-side GIF: baseline cascaded PID vs the fault-tolerant controller, same rotor failure in the pillar slalom."""
    from PIL import Image

    from quadctl.fault_experiments import EXAMPLE_T_FAIL, WAYPOINTS, Scenario, SlalomThenLand, fly, make_controller, make_sim

    t_fail = EXAMPLE_T_FAIL if t_fail is None else t_fail

    traj = SlalomThenLand(WAYPOINTS)
    ref_pts = np.array([traj(t).pos for t in np.linspace(traj.t0, traj.t0 + traj.t_path, 200)])
    panels: dict[str, list[Image.Image]] = {}
    for kind in ("PID", "FT"):
        sim = make_sim()
        m = sim.model
        m.mat_texrepeat[m.material("groundplane").id] = [1.0, 1.0]
        m.mat_reflectance[m.material("groundplane").id] = 0.0
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, height)
        m.vis.global_.fovy = 30.0  # narrower lens: less perspective distortion of the pillars
        ctrl = make_controller(kind, sim, seed=0)
        rec = _PanelRecorder(sim, kind, rotor, ref_pts, fps, width, height, ctrl, t_fail)
        res = fly(kind, Scenario(rotor=rotor, t_fail=t_fail, seed=0), sim, on_frame=rec, ctrl=ctrl)
        if res.outcome != "landed":
            rec.info["status"] = "CRASHED: " + res.outcome.replace("_", " ")
            sim.data.ctrl[:] = 0.0  # flip detected -> motors disarmed; let it fall
            for _ in range(int(2.0 / sim.dt)):
                mujoco.mj_step(sim.model, sim.data)
                rec(sim, sim.t)
        else:
            rec.info["status"] = f"LANDED  (touchdown {res.touchdown_speed or 0.0:.2f} m/s)"
            for _ in range(int(1.0 / sim.dt)):
                rec(sim, sim.t)
        rec.renderer.close()
        panels[kind] = rec.frames
    # post-hoc labels that depend on the outcome are drawn on the last frames only via info captured above
    n = max(len(v) for v in panels.values())
    combo = []
    for i in range(n):
        a = panels["PID"][min(i, len(panels["PID"]) - 1)]
        b = panels["FT"][min(i, len(panels["FT"]) - 1)]
        img = Image.new("RGB", (2 * width + 4, height), (15, 20, 30))
        img.paste(a, (0, 0))
        img.paste(b, (width + 4, 0))
        combo.append(img)
    out.parent.mkdir(parents=True, exist_ok=True)
    pal = combo[len(combo) // 2].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in combo]
    durations = [int(1000 / fps)] * len(q)
    durations[-1] = 2500
    q[0].save(out, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True)
    combo[min(len(combo) - 1, int((t_fail + 2.5) * fps))].save(out.with_name(out.stem + "_frame.png"))
    return out


def render_replan_comparison(
    out: Path = Path("media/rotor_failure_replan.gif"),
    rotor: int = 1,
    t_fail: float = 3.0,
    fps: int = 10,
    width: int = 460,
    height: int = 340,
) -> Path:
    """Before vs after: round-1 fault-tolerant controller (re-joins the path, yaw 0) vs round 2 (failure-aware
    heading + post-failure replanning to an emergency landing spot), same rotor failure in the pillar slalom."""
    from PIL import Image

    from quadctl.fault_experiments import (
        WAYPOINTS,
        Scenario,
        SlalomThenLand,
        fly,
        make_controller,
        make_sim,
        scenario_clutter,
        variant,
    )

    traj = SlalomThenLand(WAYPOINTS)
    ref_pts = np.array([traj(t).pos for t in np.linspace(traj.t0, traj.t0 + traj.t_path, 200)])
    specs = [
        ("FT", "Before: relaxed hover, re-join path", Scenario(rotor=rotor, t_fail=t_fail, seed=0), (0.2, 0.8, 1.0)),
        ("FT+R", "After: + heading + replan & land", variant(scenario_clutter, rotor, t_fail, 0), (1.0, 0.85, 0.2)),
    ]
    panels: list[list[Image.Image]] = []
    for kind, title, sc, rgb in specs:
        sim = make_sim()
        m = sim.model
        m.mat_texrepeat[m.material("groundplane").id] = [1.0, 1.0]
        m.mat_reflectance[m.material("groundplane").id] = 0.0
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, height)
        m.vis.global_.fovy = 30.0
        ctrl = make_controller(kind, sim, seed=0)
        rec = _PanelRecorder(sim, kind, rotor, ref_pts, fps, width, height, ctrl, t_fail, title=title, trail_rgb=rgb)
        res = fly(kind, sc, sim, on_frame=rec, ctrl=ctrl)
        if res.outcome != "landed":
            rec.info["status"] = "CRASHED: " + res.outcome.replace("_", " ")
            sim.data.ctrl[:] = 0.0
            for _ in range(int(2.0 / sim.dt)):
                mujoco.mj_step(sim.model, sim.data)
                rec(sim, sim.t)
        else:
            rec.info["status"] = f"LANDED in free space (touchdown {res.touchdown_speed or 0.0:.2f} m/s)"
            for _ in range(int(1.0 / sim.dt)):
                rec(sim, sim.t)
        rec.renderer.close()
        panels.append(rec.frames)
    n = max(len(v) for v in panels)
    combo = []
    for i in range(n):
        img = Image.new("RGB", (2 * width + 4, height), (15, 20, 30))
        for j, fr in enumerate(panels):
            img.paste(fr[min(i, len(fr) - 1)], (j * (width + 4), 0))
        combo.append(img)
    out.parent.mkdir(parents=True, exist_ok=True)
    pal = combo[min(len(combo) - 1, int((t_fail + 3.0) * fps))].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in combo]
    durations = [int(1000 / fps)] * len(q)
    durations[-1] = 2500
    q[0].save(out, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True)
    combo[min(len(combo) - 1, int((t_fail + 2.0) * fps))].save(out.with_name(out.stem + "_frame.png"))
    return out


class _PanelRecorder:
    """``fly(on_frame=...)`` callback: keeps a trail and renders every ``1/fps`` seconds."""

    def __init__(
        self,
        sim: QuadSim,
        kind: str,
        rotor: int,
        ref_pts: Array,
        fps: int,
        width: int,
        height: int,
        ctrl: Controller,
        t_fail: float,
        title: str | None = None,
        trail_rgb: tuple[float, float, float] | None = None,
    ) -> None:
        self.ctrl = ctrl
        self.trail_rgb = trail_rgb
        self.plan_pts: Array | None = None
        self.t_fail = t_fail
        self.renderer = mujoco.Renderer(sim.model, height=height, width=width, max_geom=3000)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = [0.0, -0.3, 0.9]
        self.cam.distance = 13.5
        self.cam.azimuth = 90.0
        self.cam.elevation = -52.0
        self.site = sim.model.site(f"thrust{rotor + 1}").id
        self.ref_pts = ref_pts
        self.every = int(round(1.0 / (fps * sim.dt)))
        self.info = {"kind": kind}
        if title is not None:
            self.info["title"] = title
        self.frames: list[Image.Image] = []
        self.trail: list[Array] = []
        self.k = 0

    def __call__(self, s: QuadSim, t: float) -> None:
        if self.k % 5 == 0:
            self.trail.append(s.data.qpos[:3].copy())
        t_det = getattr(self.ctrl, "t_detect", None)
        if t_det is not None and "det" not in self.info:
            rot = self.ctrl.detector.detected  # type: ignore[attr-defined]
            then = "replan + relaxed hover" if getattr(self.ctrl, "planner", None) is not None else "relaxed hover"
            self.info["det"] = f"detected +{1e3 * (t_det - self.t_fail):.0f} ms (rotor {rot + 1}) -> {then}"
        plan = getattr(self.ctrl, "plan", None)
        if plan is not None and self.plan_pts is None:
            ts = np.arange(plan.t0, plan.t_land + 1e-9, 0.05)
            self.plan_pts = np.array([plan(float(x)).pos for x in ts], dtype=np.float64)
        if self.k % self.every == 0:
            self.renderer.update_scene(s.data, self.cam)
            sc = self.renderer.scene
            for a, b in zip(self.ref_pts[:-1:2], self.ref_pts[2::2]):
                _add_line(sc, a, b, np.array([1.0, 1.0, 1.0, 0.5]), 0.01)
            if self.plan_pts is not None:  # emergency plan (green) and the chosen landing spot
                for a, b in zip(self.plan_pts[:-1], self.plan_pts[1:]):
                    _add_line(sc, a, b, np.array([0.3, 1.0, 0.4, 0.9]), 0.014)
                spot = self.plan_pts[-1].copy()
                spot[2] = 0.02
                _add_sphere(sc, spot, 0.12, np.array([0.3, 1.0, 0.4, 0.8]))
            n = len(self.trail)
            for i, (a, b) in enumerate(zip(self.trail[:-1], self.trail[1:])):
                al = 0.3 + 0.7 * i / max(n - 1, 1)
                if self.trail_rgb is not None:
                    col = [*self.trail_rgb, al]
                else:
                    col = [1.0, 0.55, 0.1, al] if self.info["kind"] == "PID" else [0.2, 0.8, 1.0, al]
                _add_line(sc, a, b, np.array(col), 0.018)
            if s.failed_rotors:
                _add_sphere(sc, s.data.site_xpos[self.site], 0.09, np.array([1.0, 0.1, 0.1, 1.0]))
            self.frames.append(_label(self.renderer.render(), self.info, t, s))
        self.k += 1


def _label(rgb: NDArray[np.uint8], info: dict[str, str], t: float, s: QuadSim) -> Image.Image:
    from PIL import Image, ImageDraw

    img = Image.fromarray(rgb)
    d = ImageDraw.Draw(img)
    w = img.width
    name = info.get("title") or (
        "Baseline: cascaded PID" if info["kind"] == "PID" else "Fault-tolerant: detector + relaxed hover"
    )
    d.rectangle([0, 0, w, 36], fill=(15, 20, 30))
    d.text((8, 4), f"{name}   t={t:4.1f}s", fill=(240, 240, 240))
    line2 = ""
    if s.failed_rotors:
        line2 = f"ROTOR {min(s.failed_rotors) + 1} FAILED"
        if "det" in info:
            line2 += "   " + info["det"]
        elif info["kind"] in ("FT", "FT+R"):
            line2 += "   detecting..."
    if "status" in info:
        line2 = info["status"]
    d.text((8, 20), line2, fill=(255, 120, 120) if "CRASH" in line2 or "FAILED" in line2 else (140, 230, 140))
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", default="MPC", choices=["PID", "LQR", "MPC"])
    ap.add_argument("--out", type=Path, default=Path("media/figure8.gif"))
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--rotor-failure", action="store_true", help="render media/rotor_failure.gif instead")
    ap.add_argument("--replan", action="store_true", help="render media/rotor_failure_replan.gif (round 1 vs round 2)")
    args = ap.parse_args()
    if args.replan:
        p = render_replan_comparison()
        print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")
        return
    if args.rotor_failure:
        p = render_rotor_failure()
        print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")
        return
    p = render_figure8(args.controller, args.out, args.duration)
    print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
