"""Render a GIF of the X2 flying the figure-8 with its trail and the reference path.

python -m quadctl.render --controller MPC --out media/figure8.gif
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np

from quadctl.controllers.base import Controller
from quadctl.controllers.lqr import LQRController
from quadctl.controllers.mpc import MPCController
from quadctl.controllers.pid import CascadedPID
from quadctl.rotations import Array
from quadctl.sim import Gust, QuadSim
from quadctl.trajectory import Figure8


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", default="MPC", choices=["PID", "LQR", "MPC"])
    ap.add_argument("--out", type=Path, default=Path("media/figure8.gif"))
    ap.add_argument("--duration", type=float, default=12.0)
    args = ap.parse_args()
    p = render_figure8(args.controller, args.out, args.duration)
    print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
