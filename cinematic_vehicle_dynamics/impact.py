"""Elastoplastic door and front assemblies with equal and opposite impulses."""

import math
from dataclasses import dataclass

import numpy as np

from . import chassis as p3
from . import contact as p4


@dataclass(frozen=True)
class Branch:
    name: str
    stiffness: float
    yield_force: float
    hardening: float
    ratio: float = 1.0
    seat: float = 0.0

    def compression(self, stroke):
        return max(0.0, (stroke - self.seat) * self.ratio)

    def response(self, stroke, previous):
        trial = self.stiffness * (self.compression(stroke) - previous)
        increment = max(
            0.0,
            (trial - self.yield_force - self.hardening * previous)
            / (self.stiffness + self.hardening),
        )
        permanent = previous + increment
        resistance = self.ratio * max(0.0, trial - self.stiffness * increment)
        work = (self.yield_force + self.hardening * (previous + 0.5 * increment)) * increment
        return resistance, permanent, work


DOOR = (
    Branch("beam", 240000.0, 3600.0, 105000.0),
    Branch("pillar", 270000.0, 3000.0, 95000.0, 0.62, 0.005),
    Branch("sill", 310000.0, 3000.0, 100000.0, 0.51, 0.005),
)
FRONT = (
    Branch("corner", 220000.0, 4500.0, 100000.0),
    Branch("rail", 250000.0, 3000.0, 90000.0, 0.50, 0.004),
)
NORMAL_DAMPING = 2200.0  # N s/m, active only in compression.
INITIAL_SET = ((0.0,) * len(DOOR), (0.0,) * len(FRONT))


def assembly_force(branches, stroke, memory, elastic):
    if elastic:
        return sum(
            branch.ratio * branch.stiffness * branch.compression(stroke) for branch in branches
        )
    return sum(branch.response(stroke, permanent)[0] for branch, permanent in zip(branches, memory))


def free_stroke(branches, memory):
    return min(
        branch.seat + permanent / branch.ratio for branch, permanent in zip(branches, memory)
    )


def series_response(overlap, memory, elastic=False):
    """Find a common force across the door and corner assemblies in series."""
    if elastic:
        door_free, front_free = 0.0, 0.0
    else:
        door_free = free_stroke(DOOR, memory[0])
        front_free = free_stroke(FRONT, memory[1])
    if overlap <= door_free + front_free:
        return 0.0, door_free, front_free

    low, high = door_free, overlap - front_free
    for _ in range(30):
        door = (low + high) / 2
        a = assembly_force(DOOR, door, memory[0], elastic)
        b = assembly_force(FRONT, overlap - door, memory[1], elastic)
        if a < b:
            low = door
        else:
            high = door
    door = (low + high) / 2
    front = overlap - door
    force = assembly_force(DOOR, door, memory[0], elastic)
    return force, door, front


def structural_update(door, front, memory):
    regions = [
        [branch.response(stroke, old) for branch, old in zip(branches, previous)]
        for branches, stroke, previous in zip((DOOR, FRONT), (door, front), memory)
    ]
    return (
        tuple(tuple(item[1] for item in region) for region in regions),
        tuple(tuple(item[2] for item in region) for region in regions),
    )


def contact_geometry(states):
    if (
        np.linalg.norm(states[0][:2] - states[1][:2])
        >= math.hypot(p4.LENGTH, p4.WIDTH) + p4.LOOKUP_MARGIN
    ):
        return math.inf, None, None
    return p4.signed_contact(*states)


def find_onset(states, predicted, inputs, index, dt):
    low, high = 0.0, 1.0
    while (high - low) * dt > p4.TIME_TOLERANCE:
        fraction = (low + high) / 2
        trial = [
            previous + fraction * (later - previous) for previous, later in zip(states, predicted)
        ]
        if p4.signed_contact(*trial)[0] > 0.0:
            low = fraction
        else:
            high = fraction
    hit = [
        p4.integrate(state, *control, index, dt, last=high)
        for state, control in zip(states, inputs)
    ]
    return high, hit


def velocities_at_contact(states, point):
    arms = [point - state[:2] for state in states]
    world = [p4.rotate(state[2], state[3:5]) for state in states]
    contact = [
        velocity + state[5] * p4.perp(arm) for velocity, arm, state in zip(world, arms, states)
    ]
    return arms, world, contact[0] - contact[1]


def with_damping(force, states, normal, point):
    if force <= 0.0:
        return 0.0
    normal_speed = velocities_at_contact(states, point)[2] @ normal
    return force + NORMAL_DAMPING * max(0.0, -normal_speed)


def apply_contact(states, normal, point, normal_impulse, ledger):
    """Apply a single conservative pair of wrenches with Coulomb friction."""
    tangent = p4.perp(normal)
    basis = np.array([normal, tangent])
    arms, world, before = velocities_at_contact(states, point)
    arm_perp = np.array([basis @ p4.perp(arm) for arm in arms])
    inv_mass = (2 / p3.MASS) * np.eye(2) + arm_perp.T @ arm_perp / p3.YAW_INERTIA
    limit = p4.FRICTION * normal_impulse
    tangent_impulse = float(
        np.clip(
            -(before @ tangent + inv_mass[1, 0] * normal_impulse) / inv_mass[1, 1],
            -limit,
            limit,
        )
    )
    impulse = normal * normal_impulse + tangent * tangent_impulse
    after_world = []
    for index, (sign, state, velocity, arm) in enumerate(zip((1, -1), states, world, arms)):
        yaw_before = state[5]
        state[3:5] = p4.rotate(-state[2], velocity + sign * impulse / p3.MASS)
        torque_impulse = sign * p4.cross(arm, impulse)
        state[5] += torque_impulse / p3.YAW_INERTIA
        residual = abs(p3.YAW_INERTIA * (state[5] - yaw_before) - torque_impulse)
        ledger["angular_impulse_residual_nms"][index] += residual
        after_world.append(p4.rotate(state[2], state[3:5]))
    ledger["linear_momentum_residual_ns"] += float(
        p3.MASS * np.linalg.norm(sum(after_world) - sum(world))
    )
    after = velocities_at_contact(states, point)[2]
    ledger["kinetic_energy_dissipated_j"] -= 0.5 * float(impulse @ (before + after))
    ledger["jn"] += normal_impulse
    ledger["jt"] += tangent_impulse
    ledger["impulse_on_a_world_ns"] += impulse


def new_event(time, states, normal, point):
    arms, world, relative = velocities_at_contact(states, point)
    return {
        "t": float(time),
        "x": float(point[0]),
        "y": float(point[1]),
        "jn": 0.0,
        "jt": 0.0,
        "normal_b_to_a": normal.tolist(),
        "impulse_on_a_world_ns": np.zeros(2),
        "impulse_on_b_world_ns": None,
        "contact_a_body_m": p4.rotate(-states[0][2], arms[0]).tolist(),
        "contact_b_body_m": p4.rotate(-states[1][2], arms[1]).tolist(),
        "approach_normal_ms": float(-relative @ normal),
        "relative_lateral_at_contact_ms": float(relative[1]),
        "relative_lateral_at_cg_ms": float(world[0][1] - world[1][1]),
        "separation_normal_after_ms": None,
        "yaw_rate_before_rad_s": [float(state[5]) for state in states],
        "yaw_rate_after_rad_s": None,
        "relative_lateral_after_at_contact_ms": None,
        "linear_momentum_residual_ns": 0.0,
        "angular_impulse_residual_nms": [0.0, 0.0],
        "kinetic_energy_dissipated_j": 0.0,
    }


def finalize_event(event, states, normal, point):
    relative = velocities_at_contact(states, point)[2]
    event["separation_normal_after_ms"] = float(relative @ normal)
    event["yaw_rate_after_rad_s"] = [float(state[5]) for state in states]
    event["relative_lateral_after_at_contact_ms"] = float(relative[1])


def simulate(drivers, elastic_feedback, hz, duration):
    dt = 1 / hz
    times = np.arange(duration * hz + 1) * dt
    half_steps = np.arange(2 * len(times) - 1) * (dt / 2)
    inputs = [p4.prepare_commands(driver, half_steps) for driver in drivers]
    states = [p4.initialize(driver) for driver in drivers]
    rows = np.empty((2, len(times), 19))
    diagnostics = np.empty((2, len(times), 10))
    structure = np.zeros((len(times), 8))
    geometry = np.empty(len(times))
    events = []
    memory = INITIAL_SET
    accumulated_work = [np.zeros(len(DOOR)), np.zeros(len(FRONT))]
    active = None
    active_samples = []
    event_stations = []

    for i, time in enumerate(times):
        index = 2 * i
        for car, state in enumerate(states):
            steer, ax, ay, slip, loads, utilization = p3.derivative(
                state,
                inputs[car][0][index],
                0.0,
                0.0,
                details=True,
            )
            rows[car, i] = (
                time,
                *state[:6],
                steer,
                *state[10:14],
                state[14],
                state[16],
                state[18],
                *loads,
            )
            diagnostics[car, i] = ax, ay, *slip, *utilization

        gap, normal, point = contact_geometry(states)
        geometry[i] = gap
        overlap = max(0.0, -gap)
        force, door, front = series_response(overlap, memory)
        if elastic_feedback:
            force, _, _ = series_response(overlap, INITIAL_SET, elastic=True)
        force = with_damping(force, states, normal, point)
        structure[i] = (
            time,
            door,
            front,
            DOOR[1].compression(door),
            DOOR[2].compression(door),
            free_stroke(DOOR, memory[0]),
            force,
            accumulated_work[0].sum(),
        )
        if i + 1 == len(times):
            break

        predicted = [
            p4.integrate(state, *control, index, dt) for state, control in zip(states, inputs)
        ]
        predicted_gap, _, _ = contact_geometry(predicted)
        if min(gap, predicted_gap) > 0.0:
            active = None
            states = predicted
            continue

        first = 0.0
        start = states
        if gap > 0.0:
            first, start = find_onset(states, predicted, inputs, index, dt)
        middle = (first + 1.0) / 2
        midpoint = [
            p4.integrate(state, *control, index, dt, first=first, last=middle)
            for state, control in zip(start, inputs)
        ]
        midpoint_gap, normal, point = contact_geometry(midpoint)
        overlap = max(0.0, -midpoint_gap)
        force, door, front = series_response(overlap, memory)
        memory, work = structural_update(door, front, memory)
        for total, increase in zip(accumulated_work, work):
            total += increase
        if elastic_feedback:
            force, _, _ = series_response(overlap, INITIAL_SET, elastic=True)

        force = with_damping(force, midpoint, normal, point)
        if force > 0.0:
            if active is None:
                _, start_normal, start_point = contact_geometry(start)
                active = new_event(time + first * dt, start, start_normal, start_point)
                events.append(active)
            impulse = force * (1.0 - first) * dt
            active_samples.append((float(time + middle * dt), impulse))
            arms, _, _ = velocities_at_contact(midpoint, point)
            event_stations.append(
                [p4.rotate(-state[2], arm).tolist() for state, arm in zip(midpoint, arms)]
            )
            apply_contact(midpoint, normal, point, impulse, active)
            finalize_event(active, midpoint, normal, point)
        else:
            active = None
        states = [
            p4.integrate(state, *control, index, dt, first=middle)
            for state, control in zip(midpoint, inputs)
        ]

    for event in events:
        event["impulse_on_b_world_ns"] = (-event["impulse_on_a_world_ns"]).tolist()
        event["impulse_on_a_world_ns"] = event["impulse_on_a_world_ns"].tolist()
    return (
        rows,
        diagnostics,
        structure,
        events,
        geometry,
        active_samples,
        event_stations,
        accumulated_work,
    )
