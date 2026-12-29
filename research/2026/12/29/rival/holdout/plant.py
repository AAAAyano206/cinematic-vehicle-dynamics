"""Two blind contact plants with row-specific velocity interventions."""

import numpy as np


_CHI_MASS = 14.0
_PSI_MASS = 15.0


def _chi(q, v, memory, a, b, dt, _step):
    p = np.maximum(q, 0.0)
    slip, old = memory
    sliding = np.clip(slip + p - old, -0.022, 0.022)
    updated = np.where(q > 0.0, sliding, sliding * np.exp(-dt / 0.024))
    elastic = a * (100000.0 * p + 32000.0 * updated)
    front = np.where(q > 0.0, np.maximum(elastic + 210.0 * b * v, 0.0), 0.0)
    pull = np.where(q < 0.0, 600.0 / (1.0 + np.abs(v) / 2.2), 0.0)
    return front, pull, (updated, p)


def _psi(q, v, memory, a, b, _dt, step):
    p = np.maximum(q, 0.0)
    slot = step % len(memory)
    incoming = -0.43 * memory[slot]
    elastic = a * p * (98000.0 + 2.0e6 * p)
    trial = elastic + 180.0 * b * (v - 2.0 * incoming)
    loaded = (q > 0.0) & (trial > 0.0)
    front = np.where(loaded, trial, 0.0)
    memory[slot] = np.where(loaded, v - incoming, incoming)
    shuttle = 28.0 - 42.0 * np.tanh((q + 0.070) / 0.015)
    pull = _PSI_MASS * (shuttle - 1.7 * v)
    return front, pull, memory


def _chi_state(count, _hz):
    return np.zeros(count), np.zeros(count)


def _psi_state(count, hz):
    return np.zeros((round(0.011 * hz), count))


_PLANTS = {"chi": (_CHI_MASS, _chi, _chi_state), "psi": (_PSI_MASS, _psi, _psi_state)}


def trace(task, x, hz, kick=None):
    """Return SI histories q, v and f; kicks are (zero-based step, delta-v)."""
    if task not in _PLANTS:
        raise ValueError("Expected task 'chi' or 'psi'.")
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

    mass, forces, initialize = _PLANTS[task]
    stiffness, damping, excitation = x.T
    q = np.empty((len(x), steps + 1), order="F")
    v = np.empty_like(q)
    f = np.empty((len(x), steps), order="F")
    q[:, 0] = 0.0
    v[:, 0] = 10.0 * excitation
    memory = initialize(len(x), hz)

    for step in range(steps):
        position, speed = q[:, step], v[:, step]
        front, returning, memory = forces(position, speed, memory, stiffness, damping, dt, step)
        f[:, step] = front
        next_speed = speed + (dt / mass) * (returning - front)
        if kick is not None:
            active = kick_steps == step
            next_speed[active] += delta_v[active]
        v[:, step + 1] = next_speed
        q[:, step + 1] = position + dt * next_speed
    return {"q": q, "v": v, "f": f}
