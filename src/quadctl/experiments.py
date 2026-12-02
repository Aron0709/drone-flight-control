"""Reproducible evaluation: PID vs LQR vs MPC.

Run ``python -m quadctl.experiments`` (≈3-4 min on a laptop).  Writes
``results/metrics.json`` and the figures in ``media/``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quadctl.controllers.base import Controller  # noqa: E402
from quadctl.controllers.lqr import LQRController
from quadctl.controllers.mpc import MPCController
from quadctl.controllers.pid import CascadedPID, PIDGains
from quadctl.estimation import ESKF, ComplementaryFilter, Estimator
from quadctl.metrics import max_error, recovery_time, rmse, step_metrics
from quadctl.rotations import Array, quat_sub
from quadctl.sim import Gust, QuadSim
from quadctl.simulate import run
from quadctl.trajectory import Figure8, Hover, Step

COLORS = {"PID": "#257de0", "LQR+I": "#f47230", "MPC": "#00b894", "LQR": "#6a4ce2", "MPC (no preview)": "#00b894"}
LABELS = {"LQR": "LQR (no integral, no mass adapt.)"}
REF_COLOR = "#666666"
TEXT = "#191919"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bbbbbb",
        "axes.labelcolor": TEXT,
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
        "lines.linewidth": 2.0,
        "font.size": 10,
        "legend.frameon": False,
        "figure.dpi": 110,
    }
)

F8_CENTER = np.array([0.0, 0.0, 1.5])
F8_DURATION = 18.0
F8_SKIP = 4.0  # ignore the ramp-in when computing tracking RMSE


def make_controllers(sim: QuadSim, which: tuple[str, ...] = ("PID", "LQR+I", "MPC")) -> dict[str, Callable[[], Controller]]:
    p, dt = sim.nominal, sim.dt
    makers: dict[str, Callable[[], Controller]] = {
        "PID": lambda: CascadedPID(p, dt),
        "LQR+I": lambda: LQRController(p, dt),
        "LQR": lambda: LQRController(p, dt, integral=False, adapt_mass=False),
        "MPC": lambda: MPCController(p, dt),
        "MPC (no preview)": lambda: MPCController(p, dt, preview=False),
    }
    return {k: makers[k] for k in which}


def r3(x: float) -> float | None:
    """Round for the JSON report; non-finite (e.g. "never settled") becomes null."""
    return float(round(x, 4)) if np.isfinite(x) else None


# ---------------------------------------------------------------------------
def exp_step(out: Path) -> dict[str, object]:
    sim = QuadSim()
    start, end = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 1.5])
    res: dict[str, object] = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    # A step is unknowable in advance for a real vehicle, so the plotted MPC gets no preview;
    # "MPC" (with preview of the future step) is reported in the JSON for reference only.
    for name, mk in make_controllers(sim, ("PID", "LQR+I", "MPC (no preview)", "MPC")).items():
        sim.reset(start)
        log = run(sim, mk(), Step(start, end, t_step=0.5), 6.0)  # type: ignore[arg-type]
        t = log["t"]
        mx = step_metrics(t, log["pos"][:, 0], 0.0, 1.0, 0.5)
        mz = step_metrics(t, log["pos"][:, 2], 1.0, 1.5, 0.5)
        res[name] = {"x": {k: r3(v) for k, v in mx.as_dict().items()}, "z": {k: r3(v) for k, v in mz.as_dict().items()}}
        if name == "MPC":
            continue
        ls = (0, (4, 2)) if name == "MPC (no preview)" else "-"  # dashed: it overlaps LQR+I almost exactly
        axes[0].plot(t, log["pos"][:, 0], color=COLORS[name], ls=ls, label=name)
        axes[1].plot(t, log["pos"][:, 2], color=COLORS[name], ls=ls, label=name)
    for ax, (y0, y1), lab in zip(axes, [(0, 1), (1, 1.5)], ["x [m]", "z [m]"]):
        ax.step([0, 0.5, 6], [y0, y1, y1], where="post", color=REF_COLOR, ls="--", lw=1.2, label="reference")
        ax.set_xlabel("time [s]")
        ax.set_ylabel(lab)
    axes[0].set_title("Step: 1 m lateral", loc="left", color=TEXT)
    axes[1].set_title("Step: 0.5 m climb (simultaneous)", loc="left", color=TEXT)
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "step_response.png")
    plt.close(fig)

    # Ablation: integrator without anti-windup zone
    abl: dict[str, object] = {}
    g = PIDGains()
    g.i_err_clip = np.inf
    ablations: list[tuple[str, Controller]] = [
        ("PID", CascadedPID(sim.nominal, sim.dt, g)),
        ("LQR+I", LQRController(sim.nominal, sim.dt, i_err_clip=np.inf)),
    ]
    for name, ctrl in ablations:
        sim.reset(start)
        log = run(sim, ctrl, Step(start, end, t_step=0.5), 8.0)
        mx = step_metrics(log["t"], log["pos"][:, 0], 0.0, 1.0, 0.5)
        abl[name] = {k: r3(v) for k, v in mx.as_dict().items()}
    res["ablation_no_antiwindup_x"] = abl
    return res


# ---------------------------------------------------------------------------
def _f8_run(sim: QuadSim, ctrl: Controller, estimator: Estimator | None = None) -> dict[str, Array]:
    sim.reset(F8_CENTER)
    return run(sim, ctrl, Figure8(F8_CENTER), F8_DURATION, estimator=estimator)  # type: ignore[arg-type]


def exp_figure8(out: Path) -> dict[str, object]:
    sim = QuadSim()
    res: dict[str, object] = {}
    logs: dict[str, dict[str, Array]] = {}
    k0 = int(F8_SKIP / sim.dt)
    for name, mk in make_controllers(sim).items():
        ctrl = mk()
        log = _f8_run(sim, ctrl)
        logs[name] = log
        res[name] = {
            "rmse_m": r3(rmse(log["pos"][k0:], log["ref"][k0:])),
            "max_err_m": r3(max_error(log["pos"][k0:], log["ref"][k0:])),
            # MPC re-solves every k_lift steps and holds in between: time only the solve steps
            "ctrl_ms_median": r3(float(np.median(log["solve_ms"][:: getattr(ctrl, "k_lift", 1)]))),
            "ctrl_ms_p99": r3(float(np.percentile(log["solve_ms"][:: getattr(ctrl, "k_lift", 1)], 99))),
            "crashed": bool(log["crashed"]),
        }
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.1, 1.4]})
    ref = logs["PID"]["ref"]
    axes[0].plot(ref[:, 0], ref[:, 1], color=REF_COLOR, ls="--", lw=1.2, label="reference")
    for name, log in logs.items():
        axes[0].plot(log["pos"][k0:, 0], log["pos"][k0:, 1], color=COLORS[name], lw=1.6, label=name)
        err = np.linalg.norm(log["pos"] - log["ref"], axis=1) * 100
        axes[1].plot(log["t"], err, color=COLORS[name], lw=1.6, label=f"{name}  (RMSE {res[name]['rmse_m'] * 100:.1f} cm)")  # type: ignore[index]
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].set_title("Figure-8, top view (t > 4 s)", loc="left", color=TEXT)
    axes[1].axvspan(0, F8_SKIP, color="#f2f2f2", lw=0)
    axes[1].text(0.2, axes[1].get_ylim()[1] * 0.9, "ramp-in\n(excluded)", color="#666666", fontsize=8, va="top")
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel("position error [cm]")
    axes[1].set_title("Tracking error (ground-truth state)", loc="left", color=TEXT)
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "figure8_tracking.png")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
def exp_estimation(out: Path, seeds: tuple[int, ...] = (0, 1, 2)) -> dict[str, object]:
    """Figure-8 with the controllers fed by estimated (noisy) state instead of ground truth."""
    sim = QuadSim()
    res: dict[str, object] = {}
    k0 = int(F8_SKIP / sim.dt)
    for est_name, est_cls in [("ESKF", ESKF), ("Complementary", ComplementaryFilter)]:
        res[est_name] = {}
        for name, mk in make_controllers(sim).items():
            track, perr, aerr, crashes = [], [], [], 0
            for seed in seeds:
                log = _f8_run(sim, mk(), est_cls(seed=seed))
                crashes += int(log["crashed"])
                track.append(rmse(log["pos"][k0:], log["ref"][k0:]))
                perr.append(rmse(log["pos"], log["est_pos"]))
                att = np.array([np.linalg.norm(quat_sub(a, b)) for a, b in zip(log["quat"], log["est_quat"])])
                aerr.append(float(np.degrees(np.sqrt(np.mean(att**2)))))
            res[est_name][name] = {  # type: ignore[index]
                "track_rmse_m": r3(float(np.mean(track))),
                "est_pos_rmse_m": r3(float(np.mean(perr))),
                "est_att_rmse_deg": r3(float(np.mean(aerr))),
                "crashes": crashes,
                "seeds": len(seeds),
            }
    return res


# ---------------------------------------------------------------------------
def exp_gust(out: Path) -> dict[str, object]:
    sim = QuadSim()
    hover = np.array([0.0, 0.0, 1.5])
    gust = Gust(t_start=1.0, duration=0.6, force=np.array([6.0, 0.0, 0.0]))
    payload_t = 5.0
    res: dict[str, object] = {}
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"height_ratios": [1, 2.4]})
    for name, mk in make_controllers(sim).items():
        sim.reset(hover)
        sim.gusts = [gust]

        def pickup(s: QuadSim, t: float) -> None:
            s.set_mass_scale(1.3 if t >= payload_t else 1.0)

        log = run(sim, mk(), Hover(hover), 10.0, on_step=pickup)  # type: ignore[arg-type]
        sim.set_mass_scale(1.0)
        sim.gusts = []
        t = log["t"]
        err = np.linalg.norm(log["pos"] - log["ref"], axis=1)
        g_mask = (t >= gust.t_start) & (t < payload_t)
        p_mask = t >= payload_t
        res[name] = {
            "gust_max_dev_m": r3(float(err[g_mask].max())),
            "gust_recovery_s_to_5cm": r3(recovery_time(t[t < payload_t], err[t < payload_t], gust.t_start, 0.05)),
            "payload_max_drop_m": r3(float(np.max(log["ref"][p_mask, 2] - log["pos"][p_mask, 2]))),
            "payload_recovery_s_to_2cm": r3(recovery_time(t, err, payload_t, 0.02)),
            "crashed": bool(log["crashed"]),
        }
        axes[1].plot(t, err * 100, color=COLORS[name], label=name)
    # Ablation: same payload pickup without the online mass estimator (integrator only)
    abl: dict[str, object] = {}
    no_adapt: list[tuple[str, Controller]] = [
        ("PID", CascadedPID(sim.nominal, sim.dt, adapt_mass=False)),
        ("LQR+I", LQRController(sim.nominal, sim.dt, adapt_mass=False)),
        ("MPC", MPCController(sim.nominal, sim.dt, adapt_mass=False)),
    ]
    for name, ctrl in no_adapt:
        sim.reset(hover)
        alog = run(sim, ctrl, Hover(hover), 10.0, on_step=lambda s, tt: s.set_mass_scale(1.3 if tt >= payload_t else 1.0))  # noqa: E501
        sim.set_mass_scale(1.0)
        ta = alog["t"]
        ea = np.linalg.norm(alog["pos"] - alog["ref"], axis=1)
        abl[name] = {
            "payload_max_drop_m": r3(float(np.max(alog["ref"][ta >= payload_t, 2] - alog["pos"][ta >= payload_t, 2]))),
            "payload_recovery_s_to_2cm": r3(recovery_time(ta, ea, payload_t, 0.02)),
        }
    res["ablation_no_mass_adaptation"] = abl
    axes[0].plot(t, log["force"][:, 0], color="#444444", lw=1.5)
    axes[0].set_ylabel("gust Fx [N]")
    axes[0].set_title("Disturbance rejection: 6 N gust at t=1 s, +30 % payload at t=5 s", loc="left", color=TEXT)
    axes[1].axvline(payload_t, color="#999999", ls=":", lw=1.2)
    axes[1].text(payload_t + 0.1, axes[1].get_ylim()[1] * 0.85, "payload +30 %", color="#666666", fontsize=8)
    axes[1].set_ylabel("position error [cm]")
    axes[1].set_xlabel("time [s]")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "disturbance_rejection.png")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
def exp_mass(out: Path, scales: tuple[float, ...] = (0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.4)) -> dict[str, object]:
    """True mass (and inertia) scaled; controllers keep the nominal model."""
    sim = QuadSim()
    k0 = int(F8_SKIP / sim.dt)
    res: dict[str, object] = {}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for name, mk in make_controllers(sim, ("PID", "LQR+I", "LQR", "MPC")).items():
        rows = []
        for s in scales:
            sim.set_mass_scale(s)
            log = _f8_run(sim, mk())
            sim.reset(np.array([0.0, 0.0, 1.5]))
            hov = run(sim, mk(), Hover(np.array([0.0, 0.0, 1.5])), 5.0)  # type: ignore[arg-type]
            crashed = bool(log["crashed"]) or bool(hov["crashed"])
            rows.append(
                {
                    "mass_scale": s,
                    "f8_rmse_m": r3(rmse(log["pos"][k0:], log["ref"][k0:])) if not crashed else None,
                    "hover_z_err_m": r3(float(np.mean(1.5 - hov["pos"][-200:, 2]))) if not crashed else None,
                    "rotor_saturation_frac": r3(float(np.mean((log["cmd"] >= 12.999) | (log["cmd"] <= 1e-3)))),
                    "crashed": crashed,
                }
            )
        sim.set_mass_scale(1.0)
        res[name] = rows
        xs = [r["mass_scale"] for r in rows if not r["crashed"]]
        ys = [r["f8_rmse_m"] * 100 for r in rows if not r["crashed"]]  # type: ignore[operator]
        axes[0].plot(xs, ys, "o-", color=COLORS[name], ms=5, label=name)
        axes[1].plot(
            xs,
            [r["hover_z_err_m"] * 100 for r in rows if not r["crashed"]],  # type: ignore[operator]
            "o-",
            color=COLORS[name],
            ms=5,
            label=LABELS.get(name, name),
        )  # type: ignore[operator]
        xc = [r["mass_scale"] for r in rows if r["crashed"]]
        if xc:
            axes[0].plot(xc, [axes[0].get_ylim()[1]] * len(xc), "x", color=COLORS[name], ms=8)
    axes[0].set_xlabel("true mass / nominal mass")
    axes[0].set_ylabel("figure-8 RMSE [cm]")
    axes[0].set_title("Tracking under mass mismatch", loc="left", color=TEXT)
    axes[1].set_xlabel("true mass / nominal mass")
    axes[1].set_ylabel("hover altitude sag [cm]")
    axes[1].set_title("Steady-state altitude error after 5 s", loc="left", color=TEXT)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "mass_robustness.png")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
def exp_yaw(out: Path) -> dict[str, object]:
    """Same 1 m step flown at different headings: heading-frame LQR vs naive world-frame LQR."""
    sim = QuadSim()
    res: dict[str, object] = {}
    start, end = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 1.5])
    variants: list[tuple[str, Controller]] = [
        ("LQR+I heading-frame", LQRController(sim.nominal, sim.dt)),
        ("LQR+I naive world-frame", LQRController(sim.nominal, sim.dt, yaw_frame=False)),
        ("PID", CascadedPID(sim.nominal, sim.dt)),
    ]
    for label, ctrl in variants:
        rows = {}
        for deg in (0, 45, 90, 180):
            yaw = np.radians(deg)
            sim.reset(start, yaw=yaw)
            log = run(sim, ctrl, Step(start, end, 0.5, yaw=yaw), 6.0)
            rows[str(deg)] = {
                "crashed": bool(log["crashed"]),
                "final_err_m": r3(float(np.linalg.norm(log["pos"][-1] - end))),
            }
        res[label] = rows
    return res


EXPERIMENTS = {
    "step": exp_step,
    "figure8": exp_figure8,
    "estimation": exp_estimation,
    "gust": exp_gust,
    "mass": exp_mass,
    "yaw": exp_yaw,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    ap.add_argument("--media", type=Path, default=Path("media"))
    ap.add_argument("--results", type=Path, default=Path("results/metrics.json"))
    args = ap.parse_args()
    args.media.mkdir(parents=True, exist_ok=True)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, object] = json.loads(args.results.read_text()) if args.results.exists() else {}
    for name in args.only:
        t0 = time.time()
        results[name] = EXPERIMENTS[name](args.media)
        print(f"[{name}] done in {time.time() - t0:.1f}s")
        print(json.dumps(results[name], indent=1)[:3000])
        args.results.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
