"""One-dimensional contact traces and causal geometric event readout."""

import numpy as np


DURATION_S = 0.32
CLOCKS_HZ = (4800, 9600)
MASS_KG = 250.0
STIFFNESS_N_M = 1_600_000.0
DAMPING_N_S_M = 4_000.0
RETURN_ACCELERATION_M_S2 = {"spring": 0.0, "drive": 90.0, "stop": 36.0}
STOP_CLEARANCE_M = 0.040
STOP_STIFFNESS_N_M2 = 18_000_000.0


def _step_seconds(hz):
    if hz not in CLOCKS_HZ:
        raise ValueError("Expected a clock of 4800 or 9600 Hz.")
    return 1.0 / hz


def trace(task, x, hz):
    """Return SI position and velocity at step boundaries and force at step starts.

    Tasks are `spring`, `drive`, and `stop`. An external return acceleration
    acts only in the gap. Contact uses a unilateral spring and damper, with
    a progressive secondary stop in the `stop` task.
    """
    if task not in RETURN_ACCELERATION_M_S2:
        raise ValueError("Expected task 'spring', 'drive', or 'stop'.")
    dt = _step_seconds(hz)
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("Expected a finite (N, 3) input array.")
    material = x[:, :2]
    excitation = x[:, 2]
    if np.any((material < 0.68) | (material > 1.32)):
        raise ValueError("Expected material scales in [0.68, 1.32].")
    if np.any((excitation < 0.0) | (excitation > 1.0)):
        raise ValueError("Expected excitations in [0, 1].")

    steps = round(DURATION_S * hz)
    q = np.empty((len(x), steps + 1))
    v = np.empty_like(q)
    f = np.empty((len(x), steps))
    q[:, 0] = 0.0
    v[:, 0] = 10.0 * excitation
    stiffness = STIFFNESS_N_M * x[:, 0]
    damping = DAMPING_N_S_M * x[:, 1]
    return_acceleration = RETURN_ACCELERATION_M_S2[task]
    stop_stiffness = STOP_STIFFNESS_N_M2 * x[:, 0] if task == "stop" else 0.0
    for k in range(steps):
        position, velocity = q[:, k], v[:, k]
        stop_compression = np.maximum(position - STOP_CLEARANCE_M, 0.0)
        normal = stiffness * position + damping * velocity + stop_stiffness * stop_compression**2
        f[:, k] = np.where(position > 0.0, np.maximum(normal, 0.0), 0.0)
        acceleration = return_acceleration * (position < 0.0) - f[:, k] / MASS_KG
        v[:, k + 1] = velocity + dt * acceleration
        q[:, k + 1] = position + dt * v[:, k + 1]
    return {"q": q, "v": v, "f": f}


def _first(mask):
    """Return the first true column or the number of columns if absent."""
    return np.where(mask.any(axis=1), mask.argmax(axis=1), mask.shape[1])


def observe(states, hz):
    """Read six observables from finite SI traces without solving or repairing them.

    Timestamps are the first qualifying boundaries. The first recontact impulse
    integrates the observed part of the second positive-position interval.
    """
    dt = _step_seconds(hz)
    q, v, f = (np.asarray(states[key], dtype=float) for key in ("q", "v", "f"))
    if q.ndim != 2 or q.shape[1] < 2 or q.shape != v.shape:
        raise ValueError("Expected matching (N, T+1) position and velocity arrays with T >= 1.")
    if f.shape != (q.shape[0], q.shape[1] - 1):
        raise ValueError("Expected a force array of shape (N, T).")
    if not all(np.isfinite(array).all() for array in (q, v, f)):
        raise ValueError("Position, velocity, and force must be finite.")

    boundaries = q.shape[1]
    index = np.arange(boundaries)
    positive = q > 0.0
    pressed = _first(positive)
    separation = _first(~positive & (index > pressed[:, None]))
    slows = (v[:, :-1] > 0.0) & (v[:, 1:] <= 0.0)
    in_first_contact = (index[1:] > pressed[:, None]) & (index[1:] < separation[:, None])
    unload = 1 + _first(slows & in_first_contact)
    recontact = _first(positive & (index > separation[:, None]))
    recontact_end = _first(~positive & (index > recontact[:, None]))

    out = np.full((q.shape[0], 6), np.nan)
    out[:, 0] = np.maximum(q.max(axis=1), 0.0) * 1_000.0
    for column, event in ((1, unload), (2, separation), (4, recontact)):
        detected = event < boundaries
        out[detected, column] = event[detected] * (1_000.0 * dt)
    separated = np.flatnonzero(separation < boundaries)
    opening_speed = -v[separated, separation[separated]]
    out[separated, 3] = np.where(opening_speed >= 0.0, opening_speed, np.nan)
    observed = recontact < boundaries - 1
    within_recontact = (index[:-1] >= recontact[observed, None]) & (
        index[:-1] < recontact_end[observed, None]
    )
    out[observed, 5] = f[observed].sum(axis=1, where=within_recontact) * dt
    return out
