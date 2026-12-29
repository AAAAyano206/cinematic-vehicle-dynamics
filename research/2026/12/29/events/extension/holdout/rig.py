"""Two independent blind single-coordinate contact rigs."""

import numpy as np


_DELTA_MASS = 16.0


def _gamma(q, v, memory, a, b, dt):
    p = np.maximum(q, 0.0)
    front = np.maximum(a * (72000.0 * p + 66000.0 * (p - memory)), 0.0)
    front = np.where(q > 0.0, front, 0.0)
    pull = -5100.0 * q / (1.0 + (q / 0.18)**2)
    update = memory + (p - memory) * (-np.expm1(-dt * a / (0.014 * b)))
    return front, pull, update


def _delta(q, v, memory, a, b, dt):
    p = np.maximum(q, 0.0)
    elastic = a * (60000.0 * p + 4.2e6 * p**2)
    damping = 220.0 * b * v / (1.0 + np.abs(v) / 3.0)
    front = np.where(q > 0.0, np.maximum(elastic + damping, 0.0), 0.0)
    recruit = np.where(q > 0.0, np.maximum(v, 0.0) / 0.024, 0.0)
    rate = recruit + 1.0 / 0.42
    target = recruit / rate
    update = memory + (target - memory) * (-np.expm1(-dt * rate))
    opening = -np.expm1(np.minimum(q, 0.0) / 0.012)
    pull = _DELTA_MASS * 64.0 * memory * opening
    return front, pull, update


_RIGS = {"gamma": (15.0, _gamma), "delta": (_DELTA_MASS, _delta)}


def trace(task, x, hz):
    """Return SI histories q, v and positive front reaction f for 0.32 s."""
    if task not in _RIGS:
        raise ValueError("Expected task 'gamma' or 'delta'.")
    if hz not in (4800, 9600):
        raise ValueError("Expected 4800 or 9600 Hz.")
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("Expected an (N, 3) input array.")
    if not np.isfinite(x).all() or not ((0.68 <= x[:, :2]) & (x[:, :2] <= 1.32)).all():
        raise ValueError("Expected finite inputs and material scales in [0.68, 1.32].")
    if not ((0.0 <= x[:, 2]) & (x[:, 2] <= 1.0)).all():
        raise ValueError("Expected excitation in [0, 1].")

    mass, forces = _RIGS[task]
    stiffness, damping, excitation = x.T
    steps = round(0.32 * hz)
    dt = 1.0 / hz
    q = np.empty((len(x), steps + 1), order="F")
    v = np.empty_like(q)
    f = np.empty((len(x), steps), order="F")
    q[:, 0] = 0.0
    v[:, 0] = 10.0 * excitation
    memory = np.zeros(len(x))
    for step in range(steps):
        position, speed = q[:, step], v[:, step]
        front, returning, memory = forces(position, speed, memory, stiffness, damping, dt)
        f[:, step] = front
        v[:, step + 1] = speed + (dt / mass) * (returning - front)
        q[:, step + 1] = position + dt * v[:, step + 1]
    return {"q": q, "v": v, "f": f}
