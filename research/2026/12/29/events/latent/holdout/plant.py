"""Deterministic, vectorized single-coordinate benchmark plants in SI units."""
import numpy as np


def _thermal(dr, speed, internal, spring_factor, damper_factor, dt):
    MASS = 1.800352941
    K = 38505.88235
    C = 20.19607843
    DRIVE = 20.45882353
    SURFACE = 0.000505254902
    STIFFNESS_CHANGE = 0.2339215686
    DRAG_CHANGE = 0.7421568627
    WORK = 11.83333333
    COOLING = 6.539607843
    BEND = 0.09
    LENGTH = 0.01066666667
    depth = np.maximum(dr, 0.0)
    normalized_depth = depth / LENGTH
    engagement = depth / (depth + SURFACE)
    response = internal * internal
    backbone = 1.0 + BEND * (np.tanh(normalized_depth))
    stiffness = K * spring_factor * (1.0 - STIFFNESS_CHANGE * response)
    elastic = stiffness * depth * backbone
    damping = C * damper_factor * (1.0 + DRAG_CHANGE * response)
    force = np.where(dr > 0.0, np.maximum(elastic + damping * engagement * speed, 0.0), 0.0)
    heating = np.maximum((force - elastic) * speed, 0.0) / WORK
    new_internal = np.clip(internal + dt * (heating * (1.0 - internal) - COOLING * internal), 0.0, 1.0)
    return force, new_internal, DRIVE - force / MASS


def _clearance(dr, speed, internal, spring_factor, damper_factor, dt):
    MASS = 1.557686275
    K = 34500
    C = 17.98039216
    DRIVE = 20.68235294
    SURFACE = 0.000684
    GAP = 0.001725882353
    OPENING = 0.008376470588
    SCALE = 0.8649019608
    REDUCTION = 0.4165882353
    TRAVEL = 0.008870588235
    SLIP = 0.003708627451
    depth = np.maximum(dr, 0.0)
    engagement = depth / (depth + SURFACE)
    secondary_depth = np.maximum(depth - GAP - OPENING * internal, 0.0)
    progression = internal * internal
    secondary_stiffness = SCALE * (1.0 - REDUCTION * progression)
    elastic = K * spring_factor * (depth + secondary_stiffness * (secondary_depth * secondary_depth / (secondary_depth + SLIP)))
    force = np.where(dr > 0.0, np.maximum(elastic + C * damper_factor * engagement * speed, 0.0), 0.0)
    loading_rate = np.maximum(speed, 0.0) * (np.tanh(secondary_depth / SLIP)) / TRAVEL
    new_internal = internal + (1.0 - internal) * (-np.expm1(-dt * loading_rate))
    return force, new_internal, DRIVE - force / MASS


_TASKS = {"omega": _thermal, "sigma": _clearance}


def trace(task, x, hz):
    """Return q and v at state nodes and f at the start of each update window."""
    if task not in _TASKS:
        raise ValueError("unknown task")
    if hz not in (4800, 9600):
        raise ValueError("hz must be 4800 or 9600")
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("x must be a finite (N, 3) array")
    if np.any(x[:, :2] <= 0.0) or np.any((x[:, 2] < 0.0) | (x[:, 2] > 1.0)):
        raise ValueError("invalid stiffness, damping or excitation")
    steps = 8 * int(hz) // 25
    dt = 1.0 / hz
    q = np.empty((x.shape[0], steps + 1), dtype=np.float64)
    v = np.empty_like(q)
    f = np.empty((x.shape[0], steps), dtype=np.float64)
    q[:, 0] = 0.0
    v[:, 0] = 10.0 * x[:, 2]
    internal = np.zeros(x.shape[0], dtype=np.float64)
    spring_factor, damper_factor = x[:, 0], x[:, 1]
    update = _TASKS[task]
    for step in range(steps):
        reaction, internal, acceleration = update(
            q[:, step], v[:, step], internal, spring_factor, damper_factor, dt
        )
        f[:, step] = reaction
        v[:, step + 1] = v[:, step] + dt * acceleration
        q[:, step + 1] = q[:, step] + dt * v[:, step + 1]
    return {"q": q, "v": v, "f": f}
