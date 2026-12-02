"""Performance metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from quadctl.rotations import Array


@dataclass
class StepMetrics:
    rise_time: float  # 10 -> 90 % [s]
    overshoot_pct: float
    settling_time: float  # time to stay within band [s]
    steady_state_error: float  # |error| averaged over last 0.5 s [m]

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def step_metrics(t: Array, y: Array, y0: float, y1: float, t_step: float, band: float = 0.02) -> StepMetrics:
    """Classic step metrics for a scalar response ``y`` stepping from y0 to y1 at ``t_step``.

    ``band`` is the settling band as a fraction of the step size (2 % default).
    """
    mask = t >= t_step
    tt, yy = t[mask] - t_step, y[mask]
    span = y1 - y0
    frac = (yy - y0) / span
    i10 = np.argmax(frac >= 0.1) if np.any(frac >= 0.1) else None
    i90 = np.argmax(frac >= 0.9) if np.any(frac >= 0.9) else None
    rise = float(tt[i90] - tt[i10]) if i10 is not None and i90 is not None else float("nan")
    overshoot = float(max(0.0, (frac.max() - 1.0) * 100.0))
    outside = np.abs(frac - 1.0) > band
    settle = (
        float(tt[np.nonzero(outside)[0][-1] + 1])
        if np.any(outside) and np.nonzero(outside)[0][-1] + 1 < len(tt)
        else (0.0 if not np.any(outside) else float("nan"))
    )
    tail = tt >= tt[-1] - 0.5
    sse = float(np.mean(np.abs(yy[tail] - y1)))
    return StepMetrics(rise, overshoot, settle, sse)


def rmse(a: Array, b: Array) -> float:
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def max_error(a: Array, b: Array) -> float:
    return float(np.max(np.linalg.norm(a - b, axis=1)))


def recovery_time(t: Array, err: Array, t_after: float, tol: float) -> float:
    """Time after ``t_after`` until the error norm drops (and stays) below ``tol``."""
    mask = t >= t_after
    tt, ee = t[mask], err[mask]
    above = np.nonzero(ee > tol)[0]
    if len(above) == 0:
        return 0.0
    if above[-1] + 1 >= len(tt):
        return float("nan")
    return float(tt[above[-1] + 1] - t_after)
