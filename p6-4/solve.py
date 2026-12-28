#!/usr/bin/env python3
"""Solve the P5 strike 15 replay with two side-contact feedback laws."""

from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
P5 = OUT.parents[1] / "2026-12-28-crush"
source = runpy.run_path(str(P5 / "side" / "generate.py"))
p4 = source["p4"]
p3 = p4.p3
DRIVERS = tuple(
    replace(driver, x=3.34 if index == 0 else driver.x, y=-driver.y,
            lanes=tuple((start, stop, -target) for start, stop, target in driver.lanes))
    for index, driver in enumerate(source["DRIVERS"])
)
PULSE_HEADER = "time,a_depth,b_depth,a_local_x,b_local_x"
STRUCTURE_HEADER = "t,door,front,pillar,sill,permanent,force,work"


@dataclass(frozen=True)
class Branch:
    name: str
    stiffness: float
    yield_force: float
    hardening: float
    ratio: float = 1.
    seat: float = 0.

    def compression(self, stroke):
        return max(0., (stroke - self.seat) * self.ratio)

    def response(self, stroke, previous):
        trial = self.stiffness * (self.compression(stroke) - previous)
        increment = max(0., (trial - self.yield_force - self.hardening * previous)
                        / (self.stiffness + self.hardening))
        permanent = previous + increment
        resistance = self.ratio * max(0., trial - self.stiffness * increment)
        work = (self.yield_force + self.hardening * (previous + .5 * increment)) * increment
        return resistance, permanent, work


DOOR = (
    Branch("beam", 240000., 3600., 105000.),
    Branch("pillar", 270000., 3000., 95000., .62, .005),
    Branch("sill", 310000., 3000., 100000., .51, .005),
)
FRONT = (
    Branch("corner", 220000., 4500., 100000.),
    Branch("rail", 250000., 3000., 90000., .50, .004),
)
NORMAL_DAMPING = 2200.  # N s/m, active only in compression.
INITIAL_SET = ((0.,) * len(DOOR), (0.,) * len(FRONT))


def assembly_force(branches, stroke, memory, elastic):
    if elastic:
        return sum(branch.ratio * branch.stiffness * branch.compression(stroke)
                   for branch in branches)
    return sum(branch.response(stroke, permanent)[0]
               for branch, permanent in zip(branches, memory))


def free_stroke(branches, memory):
    return min(branch.seat + permanent / branch.ratio
               for branch, permanent in zip(branches, memory))


def series_response(overlap, memory, elastic=False):
    """Find a common force across the door and corner assemblies in series."""
    if elastic:
        door_free, front_free = 0., 0.
    else:
        door_free = free_stroke(DOOR, memory[0])
        front_free = free_stroke(FRONT, memory[1])
    if overlap <= door_free + front_free:
        return 0., door_free, front_free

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
    if np.linalg.norm(states[0][:2] - states[1][:2]) >= math.hypot(p4.LENGTH, p4.WIDTH) + p4.LOOKUP_MARGIN:
        return math.inf, None, None
    return p4.signed_contact(*states)


def find_onset(states, predicted, inputs, index, dt):
    low, high = 0., 1.
    while (high - low) * dt > p4.TIME_TOLERANCE:
        fraction = (low + high) / 2
        trial = [previous + fraction * (later - previous)
                 for previous, later in zip(states, predicted)]
        if p4.signed_contact(*trial)[0] > 0.:
            low = fraction
        else:
            high = fraction
    hit = [p4.integrate(state, *control, index, dt, last=high)
           for state, control in zip(states, inputs)]
    return high, hit


def velocities_at_contact(states, point):
    arms = [point - state[:2] for state in states]
    world = [p4.rotate(state[2], state[3:5]) for state in states]
    contact = [velocity + state[5] * p4.perp(arm)
               for velocity, arm, state in zip(world, arms, states)]
    return arms, world, contact[0] - contact[1]


def with_damping(force, states, normal, point):
    if force <= 0.:
        return 0.
    normal_speed = velocities_at_contact(states, point)[2] @ normal
    return force + NORMAL_DAMPING * max(0., -normal_speed)


def apply_contact(states, normal, point, normal_impulse, ledger):
    """Apply a single conservative pair of wrenches with Coulomb friction."""
    tangent = p4.perp(normal)
    basis = np.array([normal, tangent])
    arms, world, before = velocities_at_contact(states, point)
    arm_perp = np.array([basis @ p4.perp(arm) for arm in arms])
    inv_mass = (2 / p3.MASS) * np.eye(2) + arm_perp.T @ arm_perp / p3.YAW_INERTIA
    limit = p4.FRICTION * normal_impulse
    tangent_impulse = float(np.clip(
        -(before @ tangent + inv_mass[1, 0] * normal_impulse) / inv_mass[1, 1],
        -limit, limit,
    ))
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
    ledger["kinetic_energy_dissipated_j"] -= .5 * float(impulse @ (before + after))
    ledger["jn"] += normal_impulse
    ledger["jt"] += tangent_impulse
    ledger["impulse_on_a_world_ns"] += impulse


def new_event(time, states, normal, point):
    arms, world, relative = velocities_at_contact(states, point)
    return {
        "t": float(time), "x": float(point[0]), "y": float(point[1]),
        "jn": 0., "jt": 0., "normal_b_to_a": normal.tolist(),
        "impulse_on_a_world_ns": np.zeros(2), "impulse_on_b_world_ns": None,
        "contact_a_body_m": p4.rotate(-states[0][2], arms[0]).tolist(),
        "contact_b_body_m": p4.rotate(-states[1][2], arms[1]).tolist(),
        "approach_normal_ms": float(-relative @ normal),
        "relative_lateral_at_contact_ms": float(relative[1]),
        "relative_lateral_at_cg_ms": float(world[0][1] - world[1][1]),
        "separation_normal_after_ms": None,
        "yaw_rate_before_rad_s": [float(state[5]) for state in states],
        "yaw_rate_after_rad_s": None,
        "relative_lateral_after_at_contact_ms": None,
        "linear_momentum_residual_ns": 0.,
        "angular_impulse_residual_nms": [0., 0.],
        "kinetic_energy_dissipated_j": 0.,
    }


def finalize_event(event, states, normal, point):
    relative = velocities_at_contact(states, point)[2]
    event["separation_normal_after_ms"] = float(relative @ normal)
    event["yaw_rate_after_rad_s"] = [float(state[5]) for state in states]
    event["relative_lateral_after_at_contact_ms"] = float(relative[1])


def simulate(elastic_feedback, hz):
    dt = 1 / hz
    times = np.arange(p3.DURATION * hz + 1) * dt
    half_steps = np.arange(2 * len(times) - 1) * (dt / 2)
    inputs = [p4.prepare_commands(driver, half_steps) for driver in DRIVERS]
    states = [p4.initialize(driver) for driver in DRIVERS]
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
                state, inputs[car][0][index], 0., 0., details=True,
            )
            rows[car, i] = time, *state[:6], steer, *state[10:14], state[14], state[16], state[18], *loads
            diagnostics[car, i] = ax, ay, *slip, *utilization

        gap, normal, point = contact_geometry(states)
        geometry[i] = gap
        overlap = max(0., -gap)
        force, door, front = series_response(overlap, memory)
        if elastic_feedback:
            force, _, _ = series_response(overlap, INITIAL_SET, elastic=True)
        force = with_damping(force, states, normal, point)
        structure[i] = (time, door, front, DOOR[1].compression(door), DOOR[2].compression(door),
                        free_stroke(DOOR, memory[0]), force, accumulated_work[0].sum())
        if i + 1 == len(times):
            break

        predicted = [p4.integrate(state, *control, index, dt)
                     for state, control in zip(states, inputs)]
        predicted_gap, _, _ = contact_geometry(predicted)
        if min(gap, predicted_gap) > 0.:
            active = None
            states = predicted
            continue

        first = 0.
        start = states
        if gap > 0.:
            first, start = find_onset(states, predicted, inputs, index, dt)
        middle = (first + 1.) / 2
        midpoint = [p4.integrate(state, *control, index, dt, first=first, last=middle)
                    for state, control in zip(start, inputs)]
        midpoint_gap, normal, point = contact_geometry(midpoint)
        overlap = max(0., -midpoint_gap)
        force, door, front = series_response(overlap, memory)
        memory, work = structural_update(door, front, memory)
        for total, increase in zip(accumulated_work, work):
            total += increase
        if elastic_feedback:
            force, _, _ = series_response(overlap, INITIAL_SET, elastic=True)

        force = with_damping(force, midpoint, normal, point)
        if force > 0.:
            if active is None:
                _, start_normal, start_point = contact_geometry(start)
                active = new_event(time + first * dt, start, start_normal, start_point)
                events.append(active)
            impulse = force * (1. - first) * dt
            active_samples.append((float(time + middle * dt), impulse))
            arms, _, _ = velocities_at_contact(midpoint, point)
            event_stations.append([p4.rotate(-state[2], arm).tolist()
                                   for state, arm in zip(midpoint, arms)])
            apply_contact(midpoint, normal, point, impulse, active)
            finalize_event(active, midpoint, normal, point)
        else:
            active = None
        states = [p4.integrate(state, *control, index, dt, first=middle)
                  for state, control in zip(midpoint, inputs)]

    for event in events:
        event["impulse_on_b_world_ns"] = (-event["impulse_on_a_world_ns"]).tolist()
        event["impulse_on_a_world_ns"] = event["impulse_on_a_world_ns"].tolist()
    return rows, diagnostics, structure, events, geometry, active_samples, event_stations, accumulated_work


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def export(number, result):
    rows, diagnostics, structure, events, *_ = result
    files = {}
    for car, track, checks in zip("ab", rows, diagnostics):
        name = f"{number}{car}.csv"
        files[name] = p4.write_csv(OUT / name, track, checks)[0]
    event = events[0]
    stations = np.tile([event["contact_a_body_m"][0], event["contact_b_body_m"][0]],
                       (len(structure), 1))
    pulse = np.column_stack((structure[:, :3], stations))
    for suffix, values, header in [
        ("pulse", pulse, PULSE_HEADER), ("structure", structure, STRUCTURE_HEADER),
    ]:
        name = f"{number}{suffix}.csv"
        np.savetxt(OUT / name, values, delimiter=",", header=header, comments="", fmt="%.9f")
        files[name] = digest(OUT / name)
    return files


def summarize(result):
    rows, _, structure, events, geometry, active_samples, stations, work = result
    stations = np.array(stations)
    loading = structure[:, 6] > 0.
    final_loaded = np.flatnonzero(loading)[-1]
    contact_times, impulses = np.array(active_samples).T
    initial_patch = (np.abs(stations[:, 0, 0] - events[0]["contact_a_body_m"][0]) < .25
                     ) & (np.abs(stations[:, 1, 0] - events[0]["contact_b_body_m"][0]) < .25)
    return {
        "event_count": len(events),
        "force_interval_s": [float(contact_times[0]), float(contact_times[-1])],
        "initial_patch_normal_impulse_share": float(impulses[initial_patch].sum() / impulses.sum()),
        "force_peak_n": float(structure[:, 6].max()),
        "peak_travel_m": structure[:, 1:5].max(axis=0).tolist(),
        "end_travel_m": structure[-1, 1:5].tolist(),
        "end_door_plastic_work_j": float(structure[-1, -1]),
        "plastic_work_by_branch_j": dict(zip(
            (branch.name for branch in DOOR + FRONT),
            np.concatenate(work).tolist(),
        )),
        "post_unload_travel_span_m": np.ptp(structure[final_loaded + 1:, 1:6], axis=0).tolist(),
        "minimum_undeformed_contact_clearance_m": float(geometry.min()),
        "end_geometric_clearance_m": p4.signed_contact(*rows[:, -1, 1:4])[0],
        "end_lateral_cg_gap_m": float(abs(np.diff(rows[:, -1, 2])[0])),
        "max_abs_yaw_deg": np.degrees(np.abs(rows[:, :, 3])).max(axis=1).tolist(),
        "minimum_wheel_load_n": rows[:, :, 15:].min(axis=(1, 2)).tolist(),
        "loaded_stations_min_m": stations.min(axis=0).tolist(),
        "loaded_stations_max_m": stations.max(axis=0).tolist(),
    }


def main():
    start = perf_counter()
    events = {}
    report = {}
    coarse = {}
    baseline = [np.loadtxt(P5 / "strike" / f"15{car}.csv", delimiter=",", skiprows=1)
                for car in "ab"]
    strike_event, = json.loads((P5 / "strike" / "strike.json").read_text())["15"]
    for number, elastic_feedback in ((16, False), (17, True)):
        result = coarse[number] = simulate(elastic_feedback, p3.HZ)
        rows, _, structure, hits, *_ = result
        events[str(number)] = hits
        assert len(hits) == 1, (number, hits)
        identical = rows[0, :, 0] < hits[0]["t"]
        for row, previous in zip(rows, baseline):
            assert np.allclose(row[identical], previous[identical], atol=5.1e-10, rtol=0)
        assert (structure[:, 1:] >= 0.).all() and np.isfinite(structure).all()
        assert (np.diff(structure[:, (5, 7)], axis=0) >= -1.e-12).all()
        report[str(number)] = summary = summarize(result)
        for field in ("t", "x", "y", "contact_a_body_m", "contact_b_body_m"):
            assert np.allclose(hits[0][field], strike_event[field], atol=1.e-9, rtol=0)
        first_loaded, last_loaded = np.flatnonzero(structure[:, 6] > 0)[[0, -1]]
        assert (structure[first_loaded:last_loaded + 1, 6] > 0).all()
        assert not structure[identical, 1:].any()
        assert min(summary["plastic_work_by_branch_j"].values()) > 0.
        assert max(summary["post_unload_travel_span_m"]) < 1.e-10
        assert hits[0]["separation_normal_after_ms"] > 0.
        assert summary["end_geometric_clearance_m"] > 4.
        assert max(summary["max_abs_yaw_deg"]) < 20.
        assert hits[0]["linear_momentum_residual_ns"] < 1.e-7
        if not elastic_feedback:
            assert sum(summary["plastic_work_by_branch_j"].values()) < hits[0]["kinetic_energy_dissipated_j"]
        summary["files"] = export(number, result)
        summary["pre_contact_samples_equal_to_15"] = int(identical.sum())
        print(number, hits[0], summary, flush=True)

    assert abs(events["16"][0]["jn"] - events["17"][0]["jn"]) > 100.
    for number, elastic_feedback in ((16, False), (17, True)):
        result = coarse[number]
        fine = simulate(elastic_feedback, 2 * p3.HZ)
        fine_event, = fine[3]
        event, = result[3]
        report[str(number)]["half_step"] = convergence = {
            "event_time_error_s": abs(fine_event["t"] - event["t"]),
            "normal_impulse_error_ns": abs(fine_event["jn"] - event["jn"]),
            "peak_position_error_m": float(np.linalg.norm(
                fine[0][:, ::2, 1:3] - result[0][:, :, 1:3], axis=-1).max()),
        }

        assert convergence["event_time_error_s"] < .0001
        assert convergence["normal_impulse_error_ns"] < 1.
        assert convergence["peak_position_error_m"] < .01

    (OUT / "events.json").write_text(json.dumps(events, indent=2, allow_nan=False) + "\n")
    report["python_version"] = sys.version.split()[0]
    report["numpy_version"] = np.__version__
    report["runtime_s"] = round(perf_counter() - start, 3)
    report["inputs_sha256"] = {
        name: digest(P5 / "strike" / name) for name in ("15a.csv", "15b.csv", "15pulse.csv", "strike.json")
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
