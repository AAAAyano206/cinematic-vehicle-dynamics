"""Full observations from the unchanged discovery integrators."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=2)
def _pulse(hz, duration, width):
    # Include the terminal boundary value for state output and release checks.
    elapsed = np.arange(round(hz * duration) + 1) / hz
    active = elapsed < width
    pulse = np.zeros_like(elapsed)
    rate = np.zeros_like(elapsed)
    pulse[active] = np.sin(np.pi * elapsed[active] / width) ** 2
    rate[active] = (np.pi / width) * np.sin(2.0 * np.pi * elapsed[active] / width)
    pulse.setflags(write=False)
    rate.setflags(write=False)
    return pulse, rate


class _Trace:
    def __init__(self, count, steps, dt, names):
        self.force = np.empty((count, steps))
        self.travel = np.empty_like(self.force)
        self.nodes = np.empty((count, steps + 1, len(names)))
        self.node_names = list(names)
        self.dt = dt
        self.energy = np.zeros(count)
        self.rebound = np.zeros(count)
        self.released = np.zeros(count, dtype=bool)

    def state(self, index, *values):
        for column, value in enumerate(values):
            self.nodes[:, index, column] = value

    def load(self, index, force, travel, power):
        self.force[:, index] = force
        self.travel[:, index] = travel
        self.energy += power * self.dt

    def release(self, index, next_travel, next_rate):
        first = (~self.released) & (self.travel[:, index] > 0.0) & (next_travel <= 0.0)
        self.rebound[first] = np.maximum(-next_rate[first], 0.0)
        self.released |= first

    def result(self, peak):
        return {
            "peak": 1_000.0 * peak,
            "duration": np.count_nonzero(self.force > 0.0, axis=1) * self.dt,
            "impulse": self.force.sum(axis=1) * self.dt,
            "energy": self.energy,
            "rebound": self.rebound,
            "released": self.released,
            "force": self.force,
            "travel": self.travel,
            "nodes": self.nodes,
            "node_names": self.node_names,
        }


def _suspension(stiffness_scale, damping_scale, excitation, hz):
    body_mass, wheel_mass = 325.0, 43.0
    preload = (body_mass + wheel_mass) * 9.81
    spring = 26_000.0 * stiffness_scale
    damper = 1_900.0 * damping_scale
    road_height = 0.10 * excitation
    tire_stiffness = 210_000.0
    static_compression = preload / tire_stiffness
    dt = 1.0 / hz
    body, wheel, body_v, wheel_v, peak = np.zeros((5, excitation.size))
    pulse, rate = _pulse(hz, 0.36, 0.080)
    obs = _Trace(excitation.size, pulse.size - 1, dt, (
        "body_m", "body_v_m_s", "wheel_m", "wheel_v_m_s", "road_m", "road_v_m_s",
    ))
    obs.state(0, body, body_v, wheel, wheel_v, road_height * pulse[0], road_height * rate[0])

    for step, weight in enumerate(pulse[:-1]):
        travel = wheel - body
        slip_rate = wheel_v - body_v
        bump_stop = np.maximum(travel - 0.035, 0.0)
        link = spring * travel + damper * slip_rate + 8e6 * bump_stop**2
        road = road_height * weight
        gap_coordinate = road - wheel
        normal = np.maximum(preload + tire_stiffness * gap_coordinate, 0.0)
        obs.load(step, normal, static_compression + gap_coordinate, damper * slip_rate**2)
        body_v += (dt / body_mass) * link
        wheel_v += (dt / wheel_mass) * (normal - preload - link)
        body += dt * body_v
        wheel += dt * wheel_v
        np.maximum(peak, wheel - body, out=peak)
        next_road, next_road_v = road_height * pulse[step + 1], road_height * rate[step + 1]
        obs.state(step + 1, body, body_v, wheel, wheel_v, next_road, next_road_v)
        obs.release(step, static_compression + (next_road - wheel), next_road_v - wheel_v)

    return obs.result(peak)


def _tire(stiffness_scale, damping_scale, excitation, hz):
    preload, effective_mass = 3_200.0, 36.0
    spring = 185_000.0 * stiffness_scale
    damper = 900.0 * damping_scale
    static_compression = preload / spring
    load_amplitude = 10_000.0 * excitation
    dt = 1.0 / hz
    travel, velocity, peak = np.zeros((3, excitation.size))
    pulse, _ = _pulse(hz, 0.18, 0.040)
    obs = _Trace(excitation.size, pulse.size - 1, dt, ("rim_compression_m", "rim_v_m_s"))
    obs.state(0, static_compression + travel, velocity)

    for step, weight in enumerate(pulse[:-1]):
        compression = static_compression + travel
        bottoming = np.maximum(compression - 0.034, 0.0)
        elastic = preload + spring * travel + 14e6 * bottoming**2
        contact = elastic + damper * velocity
        normal = np.where(compression > 0.0, np.maximum(contact, 0.0), 0.0)
        power = np.where(compression > 0.0, (normal - elastic) * velocity, 0.0)
        obs.load(step, normal, compression, power)
        velocity += (dt / effective_mass) * (preload + load_amplitude * weight - normal)
        travel += dt * velocity
        np.maximum(peak, travel, out=peak)
        next_compression = static_compression + travel
        obs.state(step + 1, next_compression, velocity)
        obs.release(step, next_compression, velocity)

    return obs.result(peak)


def _impact(stiffness_scale, damping_scale, excitation, hz):
    mass_a, mass_b = 1_200.0, 1_500.0
    reduced_mass = 1.0 / (1.0 / mass_a + 1.0 / mass_b)
    spring = 1.0e6 * stiffness_scale
    loss = 0.10 * damping_scale
    dt = 1.0 / hz
    overlap, peak = np.zeros((2, excitation.size))
    closing_speed = 12.0 * excitation
    share_a = mass_b / (mass_a + mass_b)
    share_b = -mass_a / (mass_a + mass_b)
    obs = _Trace(excitation.size, round(0.24 * hz), dt, ("a_m", "a_v_m_s", "b_m", "b_v_m_s"))
    obs.state(0, share_a * overlap, share_a * closing_speed, share_b * overlap, share_b * closing_speed)

    for step in range(round(0.24 * hz)):
        crush = np.maximum(overlap, 0.0)
        elastic = (spring + 4e7 * crush**2) * crush
        contact = elastic * np.maximum(1.0 + loss * closing_speed, 0.0)
        obs.load(step, contact, overlap, (contact - elastic) * closing_speed)
        closing_speed -= (dt / reduced_mass) * contact
        overlap += dt * closing_speed
        np.maximum(peak, overlap, out=peak)
        obs.state(step + 1, share_a * overlap, share_a * closing_speed, share_b * overlap, share_b * closing_speed)
        obs.release(step, overlap, closing_speed)

    return obs.result(peak)


_TASKS = {"suspension": _suspension, "tire": _tire, "impact": _impact}


def trace(task, x, hz):
    """Return aligned SI histories and event summaries for an (N, 3) batch."""
    if task not in _TASKS:
        raise ValueError("Expected task 'suspension', 'tire' or 'impact'.")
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
