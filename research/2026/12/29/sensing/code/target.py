"""Independent trace-only extension of the frozen belt and pillar integrators."""

import numpy as np


__all__ = ["trace"]


class _Trace:
    def __init__(self, count, steps, node_names, dt):
        self.dt = dt
        self.force = np.empty((count, steps))
        self.travel = np.empty((count, steps))
        self.nodes = np.zeros((count, steps + 1, len(node_names)))
        self.node_names = list(node_names)
        self.loaded_steps = np.zeros(count, dtype=np.int64)
        self.impulse = np.zeros(count)
        self.energy = np.zeros(count)
        self.rebound = np.zeros(count)
        self.released = np.zeros(count, dtype=bool)

    def step(self, step, load, position, opening_gap, drift_velocity, dissipated):
        loaded = load > 0.0
        opening = (opening_gap >= 0.0) & (drift_velocity < 0.0)
        release = ~self.released & (self.loaded_steps > 0) & ~loaded & opening
        self.rebound[release] = -drift_velocity[release]
        self.released |= release
        self.loaded_steps += loaded
        self.impulse += load * self.dt
        self.energy += dissipated
        self.force[:, step] = load
        self.travel[:, step] = position

    def result(self, peak):
        return {
            "peak": 1_000.0 * peak,
            "duration": self.loaded_steps * self.dt,
            "impulse": self.impulse,
            "energy": self.energy,
            "rebound": self.rebound,
            "released": self.released,
            "force": self.force,
            "travel": self.travel,
            "nodes": self.nodes,
            "node_names": self.node_names,
        }


def _belt(stiffness_scale, damping_scale, excitation, hz):
    dt = 1.0 / hz
    mass, slack, force_limit = 36.0, 0.035, 3_100.0
    stiffness = 52_000.0 * stiffness_scale
    damping_per_step = 300.0 * damping_scale / dt
    payout_stiffness = stiffness + damping_per_step
    deceleration_amplitude = 180.0 * excitation
    pulse_duration = 0.090
    midpoint = (np.arange(round(0.30 * hz)) + 0.5) * dt
    pulse = np.sin(np.pi * np.minimum(midpoint / pulse_duration, 1.0)) ** 2
    pulse[midpoint >= pulse_duration] = 0.0
    excursion, velocity, payout, stretch, peak = np.zeros((5, excitation.size))
    track = _Trace(
        excitation.size, len(pulse),
        ("torso_excursion_m", "torso_velocity_m_s", "webbing_payout_m", "webbing_stretch_m"), dt,
    )

    for step, weight in enumerate(pulse):
        excursion += dt * velocity
        trial_stretch = np.maximum(excursion - slack - payout, 0.0)
        trial_force = stiffness * trial_stretch + damping_per_step * (trial_stretch - stretch)
        payout_step = np.maximum(trial_force - force_limit, 0.0) / payout_stiffness
        payout += payout_step
        next_stretch = trial_stretch - payout_step
        tension = np.clip(trial_force, 0.0, force_limit)
        dashpot_work = np.maximum(
            (tension - stiffness * next_stretch) * (next_stretch - stretch), 0.0,
        )
        track.step(step, tension, excursion, slack + payout - excursion, velocity,
                   force_limit * payout_step + dashpot_work)
        stretch = next_stretch
        velocity += dt * (deceleration_amplitude * weight - tension / mass)
        np.maximum(peak, excursion, out=peak)
        track.nodes[:, step + 1, :] = np.column_stack((excursion, velocity, payout, stretch))

    return track.result(peak)


def _pillar(stiffness_scale, damping_scale, excitation, hz):
    dt = 1.0 / hz
    mass, yield_force, hardening = 440.0, 30_000.0, 220_000.0
    stiffness = 1_500_000.0 * stiffness_scale
    damping = 2_100.0 * damping_scale
    return_stiffness = stiffness + hardening
    approach_speed = 8.0 * excitation
    displacement, permanent, peak = np.zeros((3, excitation.size))
    steps = round(0.28 * hz)
    track = _Trace(
        excitation.size, steps,
        ("impact_displacement_m", "impact_velocity_m_s", "pillar_permanent_crush_m", "pillar_elastic_crush_m"),
        dt,
    )
    track.nodes[:, 0, 1] = approach_speed

    for step in range(steps):
        displacement += dt * approach_speed
        trial_force = stiffness * np.maximum(displacement - permanent, 0.0)
        threshold = yield_force + hardening * permanent
        plastic_step = np.maximum(trial_force - threshold, 0.0) / return_stiffness
        permanent += plastic_step
        elastic_force = trial_force - stiffness * plastic_step
        force = np.where(
            elastic_force > 0.0, np.maximum(elastic_force + damping * approach_speed, 0.0), 0.0,
        )
        dashpot_work = np.maximum((force - elastic_force) * approach_speed * dt, 0.0)
        track.step(step, force, displacement, permanent - displacement, approach_speed,
                   yield_force * plastic_step + dashpot_work)
        approach_speed -= (dt / mass) * force
        np.maximum(peak, displacement, out=peak)
        elastic_crush = np.maximum(displacement - permanent, 0.0)
        track.nodes[:, step + 1, :] = np.column_stack(
            (displacement, approach_speed, permanent, elastic_crush),
        )

    return track.result(peak)


_TASKS = {"belt": _belt, "pillar": _pillar}


def trace(task, x, hz):
    """Return scalar SI observables and full integration traces. Peak is in mm."""
    if task not in _TASKS:
        raise ValueError("Expected task 'belt' or 'pillar'.")
    if hz not in (4800, 9600):
        raise ValueError("Expected 4800 or 9600 Hz.")
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("Expected an (N, 3) input array.")
    if not np.isfinite(x).all() or not ((0.68 <= x[:, :2]) & (x[:, :2] <= 1.32)).all():
        raise ValueError("Expected finite inputs and material scales in [0.68, 1.32].")
    if not ((0.0 <= x[:, 2]) & (x[:, 2] <= 1.0)).all():
        raise ValueError("Expected excitation in [0, 1].")
    return _TASKS[task](*x.T, int(hz))
