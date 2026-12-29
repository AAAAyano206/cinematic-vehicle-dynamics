"""Single-coordinate blind plants and a row-specific velocity intervention."""

import numpy as np


_RHO_MASS = 14.0
_TAU_MASS = 16.0


def _rho(q, v, memory, a, b, _dt):
    p = np.maximum(q, 0.0)
    mark = np.maximum(memory, p)
    excess = np.maximum(mark - 0.014, 0.0)
    retention = 1.0 - 0.55 * excess / (0.035 + excess)
    elastic = a * p * (126000.0 * retention + 3.4e6 * p)
    front = np.where(q > 0.0, np.maximum(elastic + 270.0 * b * v, 0.0), 0.0)
    pull = -_RHO_MASS * 38.0 * np.sin(q / 0.20)
    return front, pull, mark


def _tau(q, v, memory, a, b, dt):
    p = np.maximum(q, 0.0)
    elastic = a * p * (24000.0 + 1.0e6 * np.sqrt(p))
    damping = 440.0 * b * (0.35 + 0.65 / (1.0 + memory)) * np.sqrt(p / 0.040)
    front = np.maximum(elastic + damping * v, 0.0)
    heat = np.maximum((front - elastic) * v, 0.0)
    carry = np.exp(-dt / 0.10)
    update = carry * memory + (1.0 - carry) * (0.10 / 95.0) * heat
    pull = -_TAU_MASS * (27.0**2 * (q + 0.075) + 5.5 * v)
    return front, pull, update


_PLANTS = {"rho": (_RHO_MASS, _rho), "tau": (_TAU_MASS, _tau)}


def trace(task, x, hz, kick=None):
    """Return SI histories q, v and f; kick rows are (zero-based step, delta-v)."""
    if task not in _PLANTS:
        raise ValueError("Expected task 'rho' or 'tau'.")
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
    memory = np.zeros(len(x))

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
