"""Two sealed one-coordinate contact plants with row-specific velocity kicks."""

import numpy as np


_IOTA_MASS = 13.0
_ZETA_MASS = 15.0


def _iota(q, v, memory, a, b, dt):
    pressure, old = memory
    p = np.maximum(q, 0.0)
    ratio = 1.0 + p / 0.085
    rise = 1.28 * np.log(ratio / (1.0 + old / 0.085))
    pressure = np.clip(np.exp(-dt / (0.055 * b)) * pressure + rise, -3.0, 2.2)
    gas = 1568.0 * np.expm1(pressure) / ratio**2
    front = np.where(q > 0.0, np.maximum(87000.0 * a * p + gas + 135.0 * b * v, 0.0), 0.0)
    pull = _IOTA_MASS * (18.0 - 0.11 * v * np.abs(v))
    return front, pull, (pressure, p)


def _zeta(q, v, memory, a, b, _dt):
    p = np.maximum(q, 0.0)
    latched = (p >= 0.042) | (memory[0] & (p > 0.016))
    spine = 57000.0 * p + 3.6e6 * np.maximum(p - 0.041, 0.0)**2
    elastic = a * np.where(latched, spine, 112000.0 * p)
    front = np.where(q > 0.0, np.maximum(elastic + 370.0 * b * v, 0.0), 0.0)
    pull = np.where(q < 0.0, _ZETA_MASS * 13.0 * (0.95 - v), 0.0)
    return front, pull, (latched, memory[1])


_PLANTS = {"iota": (_IOTA_MASS, _iota), "zeta": (_ZETA_MASS, _zeta)}


def trace(task, x, hz, kick=None):
    """Return SI histories q, v and f; kicks are (zero-based step, delta-v)."""
    if task not in _PLANTS:
        raise ValueError("Expected task 'iota' or 'zeta'.")
    if hz not in (4800, 9600):
        raise ValueError("Expected 4800 or 9600 Hz.")
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("Expected x with shape (N, 3).")
    if not np.isfinite(x).all() or not ((0.68 <= x[:, :2]) & (x[:, :2] <= 1.32)).all():
        raise ValueError("Expected finite inputs and material scales in [0.68, 1.32].")
    if not ((0.0 <= x[:, 2]) & (x[:, 2] <= 1.0)).all():
        raise ValueError("Expected excitation in [0, 1].")

    steps = round(0.32 * hz)
    dt = 1.0 / hz
    if kick is not None:
        pulses = np.asarray(kick, dtype=np.float64)
        if pulses.shape != (len(x), 2) or not np.isfinite(pulses).all():
            raise ValueError("Expected finite kick with shape (N, 2).")
        kick_steps, delta_v = pulses.T
        if np.any((kick_steps < 0) | (kick_steps >= steps) | (kick_steps != np.floor(kick_steps))):
            raise ValueError("Kick steps must be zero-based integers within the integration window.")
        kick_steps = kick_steps.astype(np.intp)

    mass, forces = _PLANTS[task]
    stiffness, damping, excitation = x.T
    q = np.empty((len(x), steps + 1), order="F")
    v = np.empty_like(q)
    f = np.empty((len(x), steps), order="F")
    q[:, 0] = 0.0
    v[:, 0] = 10.0 * excitation
    memory = (np.zeros(len(x), dtype=bool), np.zeros(len(x)))

    for step in range(steps):
        position, speed = q[:, step], v[:, step]
        front, returning, memory = forces(position, speed, memory, stiffness, damping, dt)
        f[:, step] = front
        next_speed = speed + (dt / mass) * (returning - front)
        if kick is not None:
            active = kick_steps == step
            next_speed[active] += delta_v[active]
        v[:, step + 1] = next_speed
        q[:, step + 1] = position + dt * next_speed
    return {"q": q, "v": v, "f": f}
