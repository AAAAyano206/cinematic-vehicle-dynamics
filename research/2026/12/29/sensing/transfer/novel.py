"""Two standalone lumped subsystems for a sealed acquisition-transfer test."""

import numpy as np


__all__ = ["trace"]

_CRUSH_K = 2_500_000.0
_FOLD_DEPTH = np.array([0., .012, .030, .056, .068, .093, .117, .133, .157, .188, .210])
_FOLD_FORCE = 1_000.0 * np.array([18., 31., 18., 22., 39., 24., 30., 52., 32., 50., 95.])
_FOLD_SLOPE = np.r_[np.diff(_FOLD_FORCE) / np.diff(_FOLD_DEPTH), 2_050_000.]
_FOLD_WORK = np.r_[
    0.0, np.cumsum(0.5 * (_FOLD_FORCE[:-1] + _FOLD_FORCE[1:]) * np.diff(_FOLD_DEPTH))
]
_DRIVE_AT_FOLD = _FOLD_DEPTH + _FOLD_FORCE / _CRUSH_K


class _History:
    def __init__(self, count, steps, node_names, dt):
        self.dt = dt
        self.names = list(node_names)
        self.force = np.empty((count, steps))
        self.travel = np.empty_like(self.force)
        self.nodes = np.zeros((count, steps + 1, len(self.names)))
        self.peak = np.zeros(count)
        self.impulse = np.zeros(count)
        self.energy = np.zeros(count)
        self.load_steps = np.zeros(count, dtype=np.int64)
        self.rebound = np.zeros(count)
        self.released = np.zeros(count, dtype=bool)

    def record(self, step, load, travel, separating, velocity, loss):
        active = load > 0.0
        released = ~self.released & (self.load_steps > 0) & ~active & separating & (velocity < 0.0)
        self.rebound[released] = -velocity[released]
        self.released |= released
        self.load_steps += active
        self.impulse += load * self.dt
        self.energy += loss
        self.force[:, step] = load
        self.travel[:, step] = travel
        np.maximum(self.peak, travel, out=self.peak)

    def result(self):
        return {
            "peak": self.peak * 1_000.0,
            "duration": self.load_steps * self.dt,
            "impulse": self.impulse,
            "energy": self.energy,
            "rebound": self.rebound,
            "released": self.released,
            "force": self.force,
            "travel": self.travel,
            "nodes": self.nodes,
            "node_names": self.names,
        }


def _fold_work(depth):
    i = np.searchsorted(_FOLD_DEPTH, depth, side="right") - 1
    delta = depth - _FOLD_DEPTH[i]
    return _FOLD_WORK[i] + delta * (_FOLD_FORCE[i] + 0.5 * _FOLD_SLOPE[i] * delta)


def _crashbox(stiffness_scale, damping_scale, excitation, hz):
    """Successive snap-down force drops and final densification."""
    dt = 1.0 / hz
    steps = round(0.30 * hz)
    mass = 340.0
    stiffness = _CRUSH_K * stiffness_scale
    damping = 720.0 * damping_scale
    travel, folded = np.zeros((2, len(excitation)))
    velocity = 8.5 * excitation
    history = _History(
        len(excitation), steps,
        ("striker_travel_m", "striker_velocity_m_s", "folded_crush_m", "elastic_crush_m"), dt,
    )
    history.nodes[:, 0, 1] = velocity

    for step in range(steps):
        travel += dt * velocity
        root = np.interp(travel, _DRIVE_AT_FOLD, _FOLD_DEPTH)
        root += np.maximum(travel - _DRIVE_AT_FOLD[-1], 0.0) / (1.0 + _FOLD_SLOPE[-1] / _CRUSH_K)
        next_folded = np.maximum(folded, root)
        elastic = np.maximum(travel - next_folded, 0.0)
        dashpot = np.where(elastic > 0.0, damping * np.maximum(velocity, 0.0), 0.0)
        load = stiffness * elastic + dashpot
        fold_loss = stiffness_scale * (_fold_work(next_folded) - _fold_work(folded))
        loss = np.maximum(fold_loss, 0.0) + dashpot * np.maximum(velocity, 0.0) * dt
        history.record(step, load, travel, travel <= next_folded, velocity, loss)
        folded = next_folded
        velocity -= (dt / mass) * load
        history.nodes[:, step + 1] = np.column_stack((travel, velocity, folded, elastic))

    return history.result()


def _hydraulic(stiffness_scale, damping_scale, excitation, hz):
    """Compressible chamber with a closing metering orifice and a relief valve."""
    dt = 1.0 / hz
    steps = round(0.34 * hz)
    mass, area = 370.0, 0.0125
    spring = 92_000.0 * stiffness_scale
    compliance = 2.8e-11 / stiffness_scale
    relief_pressure, relief_conductance = 5.2e6, 1.2e-8
    relief_root = np.sqrt(relief_pressure)
    travel, stroke, pressure = np.zeros((3, len(excitation)))
    velocity = 6.5 * excitation
    history = _History(
        len(excitation), steps,
        ("striker_travel_m", "striker_velocity_m_s", "piston_stroke_m", "chamber_pressure_pa"), dt,
    )
    history.nodes[:, 0, 1] = velocity

    for step in range(steps):
        travel += dt * velocity
        next_stroke = np.maximum(travel, 0.0)
        # Orifice conductance in m³/(s sqrt(Pa)). The passage tapers
        # between zero and 160 mm of compression and retains a finite bypass.
        metering = 4.8e-5 * (1.0 - 0.65 * np.minimum(next_stroke / 0.160, 1.0))
        metering /= np.sqrt(damping_scale)
        available = np.maximum(pressure + area * (next_stroke - stroke) / compliance, 0.0)
        linear = dt / compliance * metering
        relief_open = available > relief_pressure + linear * relief_root
        relief = np.where(relief_open, dt / compliance * relief_conductance, 0.0)
        quadratic = 1.0 + relief
        rhs = available + relief * relief_pressure
        # Backward Euler, with a noncancelling positive root in sqrt(P).
        root = 2.0 * rhs / (linear + np.sqrt(linear**2 + 4.0 * quadratic * rhs))
        pressure = root**2
        outflow = metering * root + relief_conductance * np.maximum(pressure - relief_pressure, 0.0)
        load = np.where(next_stroke > 0.0, spring * next_stroke + area * pressure, 0.0)
        history.record(step, load, travel, next_stroke == 0.0, velocity, pressure * outflow * dt)
        stroke = next_stroke
        velocity -= (dt / mass) * load
        history.nodes[:, step + 1] = np.column_stack((travel, velocity, stroke, pressure))

    return history.result()


_TASKS = {"crashbox": _crashbox, "hydraulic": _hydraulic}


def trace(task, x, hz):
    """Return the sensing trace schema for an N×3 batch. Peak is in mm."""
    if task not in _TASKS:
        raise ValueError("Expected task 'crashbox' or 'hydraulic'.")
    if hz not in (4800, 9600):
        raise ValueError("Expected 4800 or 9600 Hz.")
    values = np.asarray(x, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("Expected an (N, 3) input array of finite values.")
    if not ((0.68 <= values[:, :2]) & (values[:, :2] <= 1.32)).all():
        raise ValueError("Expected material scales in [0.68, 1.32].")
    if not ((0.0 <= values[:, 2]) & (values[:, 2] <= 1.0)).all():
        raise ValueError("Expected excitation in [0, 1].")
    return _TASKS[task](*values.T, int(hz))
