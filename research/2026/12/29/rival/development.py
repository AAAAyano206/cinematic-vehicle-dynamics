"""Three single-coordinate development rigs with unilateral front contact."""

import numpy as np


def _spring(q, v, stiffness, damping, _time):
    """Linear front pad and a constant positive dead-load acceleration."""
    compression = np.maximum(q, 0.0)
    elastic = 96_000.0 * stiffness * compression
    front = np.where(q > 0.0, np.maximum(elastic + 410.0 * damping * v, 0.0), 0.0)
    return front, 30.0


def _drive(q, v, stiffness, damping, time):
    """Hertz front pad with velocity-dependent loss and independent forcing."""
    compression = np.maximum(q, 0.0)
    elastic = 420_000.0 * stiffness * compression * np.sqrt(compression)
    front = elastic * np.maximum(1.0 + 0.14 * damping * v, 0.0)
    acceleration = 12.0 + 85.0 * np.sin(2.0 * np.pi * time / 0.20)
    return front, acceleration


def _stop(q, v, stiffness, damping, _time):
    """Progressive front pad and a separate linear rear stop at q = -0.32 m."""
    compression = np.maximum(q, 0.0)
    elastic = stiffness * (120_000.0 * compression + 230_000.0 * np.maximum(compression - 0.024, 0.0))
    front = np.maximum(elastic + 9_000.0 * damping * compression * v, 0.0)
    rear_compression = -q - 0.32
    rear = np.where(rear_compression > 0.0, np.maximum(480_000.0 * rear_compression - 500.0 * v, 0.0), 0.0)
    return front, rear / 18.0


_RIGS = {"spring": (12.0, _spring), "drive": (14.0, _drive), "stop": (18.0, _stop)}


def trace(task, x, hz, kick=None):
    """Return SI histories q, v and positive front reaction f for 0.32 seconds."""
    if task not in _RIGS:
        raise ValueError("Expected task 'spring', 'drive' or 'stop'.")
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
    for step in range(steps):
        position, speed = q[:, step], v[:, step]
        front, return_acceleration = forces(position, speed, stiffness, damping, step * dt)
        f[:, step] = front
        v[:, step + 1] = speed + dt * (return_acceleration - front / mass)
        if kick is not None:v[:,step+1]+=kick[:,1]*(kick[:,0]==step)
        q[:, step + 1] = position + dt * v[:, step + 1]
    return {"q": q, "v": v, "f": f}
