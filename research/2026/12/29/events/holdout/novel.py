"""Sealed vectorized single-coordinate contact tasks."""

import numpy as np


__all__ = ["trace"]


def _alpha(travel, velocity, stiffness, damping):
    penetration = np.maximum(travel, 0.0)
    trial = 910_000.0 * stiffness * penetration + 2_550.0 * damping * velocity
    contact = np.where(travel > 0.0, np.maximum(trial, 0.0), 0.0)
    width = 0.145
    position = travel / width
    attract = (-2.0 * 1_850.0 / width) * position * np.exp(-position**2)
    return contact, (attract - contact) / 240.0


def _beta(travel, velocity, stiffness, damping):
    penetration = np.maximum(travel, 0.0)
    spring = stiffness * (1_080_000.0 + 6_000_000.0 * penetration**2)
    trial = spring * penetration + 2_100.0 * damping * velocity
    contact = np.where(travel > 0.0, np.maximum(trial, 0.0), 0.0)
    stretch = np.maximum(-travel - 0.170, 0.0)
    engagement = -np.expm1(-stretch / 0.012)
    # Positive velocity shortens the tension member during recovery.
    tension = np.maximum(89_000.0 * stiffness * stretch
                         - 720.0 * damping * engagement * velocity, 0.0)
    return contact, (tension - contact) / 195.0


_TASKS = {"alpha": _alpha, "beta": _beta}


def trace(task, x, hz):
    """Return SI position, velocity and applied normal force for a 0.32 s batch."""
    if task not in _TASKS:
        raise ValueError("expected task 'alpha' or 'beta'")
    if hz not in (4800, 9600):
        raise ValueError("expected 4800 or 9600 Hz")
    values = np.asarray(x, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("x must be a finite (N, 3) array")
    if not ((0.68 <= values[:, :2]) & (values[:, :2] <= 1.32)).all():
        raise ValueError("stiffness and damping scales must be in [0.68, 1.32]")
    if not ((0.0 <= values[:, 2]) & (values[:, 2] <= 1.0)).all():
        raise ValueError("excitation must be in [0, 1]")

    stiffness, damping, excitation = values.T
    steps = round(0.32 * hz)
    dt = 1.0 / hz
    q = np.empty((len(values), steps + 1))
    v = np.empty_like(q)
    f = np.empty((len(values), steps))
    q[:, 0] = 0.0
    v[:, 0] = 10.0 * excitation
    apply = _TASKS[task]
    for i in range(steps):
        f[:, i], acceleration = apply(q[:, i], v[:, i], stiffness, damping)
        v[:, i + 1] = v[:, i] + dt * acceleration
        q[:, i + 1] = q[:, i] + dt * v[:, i + 1]
    return {"q": q, "v": v, "f": f}
