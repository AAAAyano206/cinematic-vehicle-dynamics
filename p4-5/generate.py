#!/usr/bin/env python3
"""Generate Tandem's synchronized two-car P3 motion CSVs and contact evidence."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

P3_SOURCE = Path(__file__).resolve().parents[2] / "2026-12-28-vector" / "motion" / "generate.py"
p3_spec = spec_from_file_location("tandem_p3_motion", P3_SOURCE)
p3 = module_from_spec(p3_spec)
sys.modules[p3_spec.name] = p3
p3_spec.loader.exec_module(p3)


LENGTH = 4.60
WIDTH = 1.86
AXLE_MIDPOINT = .168
CORNER_RADIUS = .22
RESTITUTION = .35
FRICTION = .30
# The silhouette is centered on the axle midpoint, which lies ahead of the CG.
CORE = np.array([LENGTH / 2 - CORNER_RADIUS, WIDTH / 2 - CORNER_RADIUS])
LOOKUP_MARGIN = .06
TIME_TOLERANCE = 1e-8


@dataclass(frozen=True)
class Driver:
    x: float
    y: float
    speed: float
    throttle: float
    # Open-loop knots: seconds, front-wheel steering in degrees.
    steering: tuple = ((0., 0.), (4., 0.))
    # Optional position-following targets: start, finish, world Y, in seconds/m.
    lanes: tuple = ()
    # Optional longitudinal knots: seconds, throttle, service brake.
    pedal: tuple = ()


CASES = {
    1: (Driver(4.0, 3.4, 24.5, .13), Driver(0., 0., 24., .13)),
    2: (Driver(-6.5, 3.4, 29.66, .17), Driver(0., 0., 26., .156)),
    3: (Driver(-1.6, 3.4, 31.85, .17, steering=(
        (0., 0.), (1.98, 0.), (2.18, -1.216668), (2.56, -1.216668),
        (2.86, 1.766875), (3.18, 1.766875), (3.40, 0.), (4., 0.),
    ), pedal=(
        (0., .17, 0.), (1.94, .17, 0.), (2.14, 0., .095),
        (2.94, 0., .095), (3.12, .13, 0.), (4., .13, 0.),
    )), Driver(0., 0., 27.7, .145, pedal=(
        (0., .145, 0.), (1.95, .145, 0.), (2.25, .52, 0.), (4., .52, 0.),
    ))),
    4: (Driver(2.4, 3.45, 24.3, .126, lanes=((.48, 1.58, 2.40), (2.03, 3.38, 3.45))),
        Driver(0., 0., 24., .124, lanes=((1.15, 2.15, -1.15),))),
    6: (Driver(3.75, 3.50, 24.25, .110, steering=(
        (0., 0.), (.74, 0.), (.98, -1.75), (1.32, -1.75),
        (1.51, 3.55), (1.80, 3.55), (2.06, 0.), (4., 0.),
    )), Driver(0., 0., 24.0, .136, steering=(
        (0., 0.), (1.02, 0.), (1.28, .45), (1.74, .45), (1.90, .84),
        (2.12, .84), (2.35, 0.), (4., 0.),
    ))),
}

LABELS = {
    1: "straight_gap_opens",
    2: "pass_in_adjacent_lane",
    3: "pass_then_merge",
    4: "pressure_and_evasion",
    5: "alternate_camera_of_6",
    6: "offset_side_contact",
    "6-off": "same_controls_contact_disabled",
}


def initialize(driver):
    state = np.zeros(23)
    state[:2] = driver.x, driver.y
    state[3] = driver.speed
    state[6:10] = driver.speed / p3.RADIUS
    downforce = .43 * driver.speed ** 2
    state[14] = -.0000007 * downforce
    state[18] = -downforce / 94000
    return state


def rotate(yaw, vector):
    c, s = math.cos(yaw), math.sin(yaw)
    x, y = vector
    return np.array((c * x - s * y, s * x + c * y))


def perp(vector):
    return np.array((-vector[1], vector[0]))


def cross(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def prepare_commands(driver, times):
    maneuver = p3.Maneuver("", driver.speed, tuple(
        (t, steer, driver.throttle, 0., 0.) for t, steer in driver.steering
    ))
    commands = p3.command_curve(maneuver, times)
    if driver.pedal:
        pedals = p3.Maneuver("", driver.speed, tuple(
            (t, 0., throttle, brake, 0.) for t, throttle, brake in driver.pedal
        ))
        commands[:, 1:] = p3.command_curve(pedals, times)[:, 1:]
    reference = np.zeros((len(times), 3))
    reference[:, 0] = driver.y
    previous = driver.y
    for start, finish, target in driver.lanes:
        duration = finish - start
        progress = np.clip((times - start) / duration, 0, 1)
        change = target - previous
        # Quintic transition with zero speed and acceleration at the boundaries.
        reference[:, 0] += change * progress**3 * (10 - 15*progress + 6*progress**2)
        reference[:, 1] += change / duration * 30*progress**2*(1 - progress)**2
        reference[:, 2] += change / duration**2 * 60*progress*(1 - progress)*(1 - 2*progress)
        previous = target
    return commands, reference if driver.lanes else None


def slope(state, command, reference):
    if reference is not None:
        y, speed, accel = reference
        world_vy = rotate(state[2], state[3:5])[1]
        target_ay = np.clip(accel + 10.0 * (y - state[1]) + 5.8 * (speed - world_vy), -7., 7.)
        command = command.copy()
        command[0] = target_ay * (p3.WHEELBASE / state[3]**2 - .0008) - .021 * state[5]
    return p3.derivative(state, command, 0., 0.)


def footprint(state):
    c, s = math.cos(state[2]), math.sin(state[2])
    axes = np.array([[c, s], [-s, c]])
    return state[:2] + AXLE_MIDPOINT * axes[0], axes


def closest_vertices(center, axes, other_center, other_axes):
    offsets = CORE * np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    vertices = center + offsets @ axes
    local = (vertices - other_center) @ other_axes.T
    closest = other_center + np.clip(local, -CORE, CORE) @ other_axes
    distances = np.sum((vertices - closest)**2, axis=1)
    index = int(np.argmin(distances))
    return distances[index], vertices[index], closest[index]


def signed_contact(a, b):
    """Positive rounded-body clearance, B-to-A unit normal and world contact point.

    Outside the rectangular cores, Euclidean closest features give the exact
    rounded-box separation. If the cores intersect, SAT gives the signed
    penetration along the shallowest separating axis.
    """
    ca, axes_a = footprint(a)
    cb, axes_b = footprint(b)
    diff = ca - cb
    axes = np.vstack((axes_a, axes_b))
    projection = axes @ diff
    gaps = np.abs(projection) - np.abs(axes @ axes_a.T) @ CORE - np.abs(axes @ axes_b.T) @ CORE
    axis = int(np.argmax(gaps))
    if gaps[axis] <= 0:
        return float(gaps[axis] - 2 * CORNER_RADIUS), axes[axis] * math.copysign(1, projection[axis]), (ca + cb) / 2
    distance_a, qa, qb = closest_vertices(ca, axes_a, cb, axes_b)
    distance_b, qb_other, qa_other = closest_vertices(cb, axes_b, ca, axes_a)
    if distance_b < distance_a:
        qa, qb = qa_other, qb_other
    distance = math.sqrt(min(distance_a, distance_b))
    normal = (qa - qb) / distance
    return distance - 2 * CORNER_RADIUS, normal, (qa + qb) / 2


def contact_impulse(a, b, normal, point, t):
    """Coupled normal/tangent impact solve with a Coulomb friction cone."""
    tangent = perp(normal)
    basis = np.array([normal, tangent])
    arms = (point - a[:2], point - b[:2])
    world_velocities = [rotate(state[2], state[3:5]) for state in (a, b)]
    speeds = [velocity + state[5] * perp(arm)
              for state, velocity, arm in zip((a, b), world_velocities, arms)]
    relative = speeds[0] - speeds[1]
    vn, vt = basis @ relative
    if vn >= 0:
        return None

    arm_perp = np.array([basis @ perp(arm) for arm in arms])
    inverse_mass = (2 / p3.MASS) * np.eye(2) + arm_perp.T @ arm_perp / p3.YAW_INERTIA
    target = np.array([-(1 + RESTITUTION) * vn, -vt])
    jn, jt = np.linalg.solve(inverse_mass, target)
    if abs(jt) > FRICTION * jn:
        # Select the cone boundary from the slip after a frictionless impulse.
        slip = vt + inverse_mass[1, 0] * target[0] / inverse_mass[0, 0]
        ratio = -math.copysign(FRICTION, slip)
        jn = target[0] / (inverse_mass[0, 0] + ratio * inverse_mass[0, 1])
        jt = ratio * jn
    impulse = basis.T @ np.array((jn, jt))
    before = [float(state[5]) for state in (a, b)]
    kinetic_before = sum(p3.MASS * (v @ v) + p3.YAW_INERTIA * r*r
                         for v, r in zip(world_velocities, before)) / 2
    updated = []
    for sign, state, velocity, arm in zip((1, -1), (a, b), world_velocities, arms):
        velocity_after = velocity + sign * impulse / p3.MASS
        state[3:5] = rotate(-state[2], velocity_after)
        state[5] += sign * cross(arm, impulse) / p3.YAW_INERTIA
        updated.append(rotate(state[2], state[3:5]))
    linear_residual = p3.MASS * (sum(updated) - sum(world_velocities))
    angular_residuals = [
        p3.YAW_INERTIA * (state[5] - previous) - sign * cross(arm, impulse)
        for sign, state, previous, arm in zip((1, -1), (a, b), before, arms)
    ]
    kinetic_after = sum(p3.MASS * (v @ v) + p3.YAW_INERTIA * state[5]**2
                        for v, state in zip(updated, (a, b))) / 2
    return {
        "t": t, "x": float(point[0]), "y": float(point[1]),
        "jn": float(jn), "jt": float(jt),
        "normal_b_to_a": normal.tolist(),
        "impulse_on_a_world_ns": impulse.tolist(),
        "impulse_on_b_world_ns": (-impulse).tolist(),
        "contact_a_body_m": rotate(-a[2], arms[0]).tolist(),
        "contact_b_body_m": rotate(-b[2], arms[1]).tolist(),
        "approach_normal_ms": float(-vn),
        "relative_lateral_at_contact_ms": float(relative[1]),
        "relative_lateral_at_cg_ms": float(world_velocities[0][1] - world_velocities[1][1]),
        "separation_normal_after_ms": float(vn + inverse_mass[0] @ [jn, jt]),
        "yaw_rate_before_rad_s": before,
        "yaw_rate_after_rad_s": [float(state[5]) for state in (a, b)],
        "relative_lateral_after_at_contact_ms": float(
            relative[1] + (basis.T @ (inverse_mass @ [jn, jt]))[1]
        ),
        "linear_momentum_residual_ns": np.linalg.norm(linear_residual),
        "angular_impulse_residual_nms": angular_residuals,
        "kinetic_energy_dissipated_j": float(kinetic_before - kinetic_after),
    }


def integrate(state, commands, reference, index, dt, first=0., last=1.):
    def at(fraction):
        if fraction == 0.:
            return commands[index], None if reference is None else reference[index]
        if fraction == .5:
            return commands[index+1], None if reference is None else reference[index+1]
        offset = int(fraction >= .5)
        weight = 2 * fraction - offset
        command = (1 - weight) * commands[index+offset] + weight * commands[index+offset+1]
        target = None if reference is None else (
            (1 - weight) * reference[index+offset] + weight * reference[index+offset+1]
        )
        return command, target

    span = dt * (last - first)
    midpoint = state + .5 * span * slope(state, *at(first))
    return state + span * slope(midpoint, *at((first + last) / 2))


def simulate(drivers, contact=True, hz=p3.HZ):
    dt = 1 / hz
    times = np.arange(p3.DURATION * hz + 1) * dt
    half_steps = np.arange(2 * len(times) - 1) * (dt / 2)
    inputs = [prepare_commands(driver, half_steps) for driver in drivers]
    states = [initialize(driver) for driver in drivers]
    rows = np.empty((2, len(times), 19))
    diagnostics = np.empty((2, len(times), 10))
    events = []
    for i, t in enumerate(times):
        for car, state in enumerate(states):
            steer, ax, ay, slip, loads, utilization = p3.derivative(
                state, inputs[car][0][2*i], 0., 0., details=True,
            )
            rows[car, i] = t, *state[:6], steer, *state[10:14], state[14], state[16], state[18], *loads
            diagnostics[car, i] = ax, ay, *slip, *utilization
        if i + 1 == len(times):
            break
        stepped = [integrate(state, *control, 2*i, dt)
                   for state, control in zip(states, inputs)]
        if contact and np.linalg.norm(stepped[0][:2] - stepped[1][:2]) < math.hypot(LENGTH, WIDTH) + LOOKUP_MARGIN:
            clearance = signed_contact(*stepped)[0]
            if clearance <= 0.:
                # Find zero clearance within this step, then finish the step
                # from the post-impulse velocities. Position is never reset.
                low, high = 0., 1.
                while (high - low) * dt > TIME_TOLERANCE:
                    fraction = (low + high) / 2
                    trial = [a + fraction * (b - a) for a, b in zip(states, stepped)]
                    if signed_contact(*trial)[0] > 0.:
                        low = fraction
                    else:
                        high = fraction
                at_hit = [integrate(state, *control, 2*i, dt, last=high)
                          for state, control in zip(states, inputs)]
                _, normal, point = signed_contact(*at_hit)
                event = contact_impulse(*at_hit, normal, point, float(t + high*dt))
                if event is not None:
                    events.append(event)
                    stepped = [integrate(state, *control, 2*i, dt, first=high)
                               for state, control in zip(at_hit, inputs)]
        states = stepped
    return rows, diagnostics, events


def world_lateral_speed(rows):
    return np.sin(rows[..., 3]) * rows[..., 4] + np.cos(rows[..., 3]) * rows[..., 5]


def pair_metrics(rows, events):
    a, b = rows
    dx = a[:, 1] - b[:, 1]
    dy = a[:, 2] - b[:, 2]
    t = a[:, 0]
    clearances = np.array([signed_contact(ra[1:4], rb[1:4])[0] for ra, rb in zip(a, b)])
    min_gap = int(np.argmin(clearances))
    mask = dx > 6.5
    first_clear = int(np.argmax(mask)) if mask.any() else None
    return {
        "dx_start_m": dx[0], "dx_end_m": dx[-1], "dx_min_m": dx.min(), "dx_max_m": dx.max(),
        "dy_start_m": dy[0], "dy_end_m": dy[-1], "dy_min_m": dy.min(), "dy_max_m": dy.max(),
        "t_min_dy_s": t[int(np.argmin(dy))],
        "min_clearance_m": clearances[min_gap], "min_clearance_s": t[min_gap],
        "overlap_sample_count": int((clearances < 0).sum()),
        "b_y_min_m": b[:, 2].min(), "b_y_end_m": b[-1, 2],
        "a_y_min_m": a[:, 2].min(), "a_y_end_m": a[-1, 2],
        "t_first_over_6_5_m_s": None if first_clear is None else t[first_clear],
        "dy_at_first_over_6_5_m": None if first_clear is None else dy[first_clear],
        "relative_world_lateral_speed_end_ms": world_lateral_speed(a[-1]) - world_lateral_speed(b[-1]),
        "contact_count": len(events),
    }


def require_checks(label, checks):
    failures = [name for name, passed in checks.items() if not passed]
    if failures:
        raise ValueError(f"{label}: {', '.join(failures)}")
    return {name: bool(passed) for name, passed in checks.items()}


def write_csv(path, rows, diagnostics):
    np.savetxt(path, rows, delimiter=",", header=p3.HEADER, comments="", fmt="%.9f")
    with path.open() as file:
        header = file.readline().rstrip("\n")
        actual = np.loadtxt(file, delimiter=",")
    loads = actual[:, 15:]
    gravity_and_downforce = p3.MASS * p3.GRAVITY + .43 * np.sum(actual[:, 4:6]**2, axis=1)
    checks = require_checks(path.name, {
        "p3_header_and_shape": header == p3.HEADER and actual.shape == (4801, 19),
        "csv_numeric_roundtrip": np.allclose(actual, rows, rtol=0, atol=5.1e-10),
        "finite_and_inclusive_1200_hz": np.isfinite(actual).all()
        and actual[0, 0] == 0 and actual[-1, 0] == 4
        and p3.peak_abs(actual[:, 0] - p3.TIMES) < 5.1e-10,
        "forward_and_monotonic_wheels": np.all(actual[:, 4] > 0)
        and np.all(np.diff(actual[:, 8:12], axis=0) > 0),
        "positive_load_and_tire_envelope": loads.min() > p3.LOAD_FLOOR
        and diagnostics[:, 6:].max() <= 1,
        "vertical_load_balance": p3.peak_abs(loads.sum(axis=1) - gravity_and_downforce) < 1e-5,
    })
    return sha256(path.read_bytes()).hexdigest(), checks


def validate_pair(number, rows, pair, impacts):
    dx = rows[0, :, 1] - rows[1, :, 1]
    dy = rows[0, :, 2] - rows[1, :, 2]
    checks = {
        "a_remains_left_of_b": dy.min() > 0,
        "sampled_nonpenetration": pair["min_clearance_m"] >= -1e-5,
        "contact_count": len(impacts) == (1 if number == 6 else 0),
    }
    if number == 1:
        checks["straight_gap_opens_from_4_to_6_m"] = (
            abs(dx[0] - 4) < 1e-8 and 5.85 < dx[-1] < 6.15
            and np.all(np.diff(dx) > 0) and p3.peak_abs(rows[:, :, 3]) < 1e-8
        )
    elif number == 2:
        checks["pass_with_fixed_3_4_m_lateral_spacing"] = (
            abs(dx[0] + 6.5) < 1e-8 and abs(dx[-1] - 7.5) < .1
            and p3.peak_abs(dy - 3.4) < 1e-8 and np.all(np.diff(dx) > 0)
        )
    elif number == 3:
        steering_start = CASES[number][0].steering[1][0]
        checks["pass_then_merge"] = (
            dx[0] < 0 and pair["t_first_over_6_5_m_s"] is not None
            and pair["t_first_over_6_5_m_s"] <= steering_start
            and 6.5 < dx[-1] < 11 and 0 < dy[-1] < .1
            and abs(pair["relative_world_lateral_speed_end_ms"]) < .05
        )
    elif number == 4:
        checks["near_miss_and_opening_gap"] = (
            .25 <= pair["min_clearance_m"] <= .55 and dy[-1] > dy[0]
            and pair["b_y_min_m"] < -1.2
        )
    elif number == 6 and len(impacts) == 1:
        hit = impacts[0]
        a_hit, b_hit = hit["contact_a_body_m"], hit["contact_b_body_m"]
        checks.update({
            "offset_side_contact_in_window": 1.5 <= hit["t"] <= 2.
            and a_hit[0] < -1.1 and a_hit[1] < -.65
            and b_hit[0] > 1.35 and b_hit[1] > .65,
            "point_approach_and_rebound": hit["approach_normal_ms"] >= 2.5
            and abs(hit["relative_lateral_at_contact_ms"]) >= 2.5
            and hit["separation_normal_after_ms"] > 0 and dy[-1] > dy[0],
            "friction_momentum_energy": hit["jn"] > 0
            and abs(hit["jt"]) <= FRICTION * hit["jn"] + 1e-9
            and hit["linear_momentum_residual_ns"] < 1e-8
            and p3.peak_abs(hit["angular_impulse_residual_nms"]) < 1e-8
            and hit["kinetic_energy_dissipated_j"] >= 0,
            "pose_and_relative_distance": np.all((3 <= dx) & (dx <= 6)) and dy.max() < 7
            and p3.peak_abs(np.degrees(rows[:, :, 3])) < 18,
        })
    return require_checks(number, checks)


def half_step_evidence(number, coarse, fine, events, fine_events):
    error = coarse - fine[:, ::2]
    comparison = {
        "position_max_m": np.linalg.norm(error[:, :, 1:3], axis=2).max(),
        "yaw_max_deg": p3.peak_abs(np.degrees(error[:, :, 3])),
        "wheel_phase_max_rad": p3.peak_abs(error[:, :, 8:12]),
    }
    require_checks(f"{number} at 2400 Hz", {
        "count_matches": len(events) == len(fine_events),
        "position_yaw_and_wheel_phase": comparison["position_max_m"] < .01
        and comparison["yaw_max_deg"] < .06 and comparison["wheel_phase_max_rad"] < .08,
    })
    if events:
        coarse_hit, fine_hit = events[0], fine_events[0]
        comparison["contact_time_error_s"] = abs(coarse_hit["t"] - fine_hit["t"])
        comparison["normal_impulse_error_ns"] = abs(coarse_hit["jn"] - fine_hit["jn"])
        require_checks(f"{number} impact at 2400 Hz", {
            "time_and_impulse": comparison["contact_time_error_s"] < 2e-4
            and comparison["normal_impulse_error_ns"] < 2.,
        })
    return comparison


def counterfactual_evidence(on, off, event, pair_off):
    hit = event["t"]
    pre_hit = on[0, :, 0] < hit
    index = int(np.count_nonzero(pre_hit))
    r_difference = on[:, :, 6] - off[:, :, 6]
    jump = np.array(event["yaw_rate_after_rad_s"]) - event["yaw_rate_before_rad_s"]
    require_checks("6 with contact disabled", {
        "exact_pre_contact_match": np.array_equal(on[:, pre_hit], off[:, pre_hit]),
        "counterfactual_has_overlap": pair_off["overlap_sample_count"] > 0,
        "bilateral_yaw_response": np.all(np.abs(jump) > .5),
    })
    return {
        "initial_states_and_open_loop_controls_identical": True,
        "identical_pre_contact_samples": index,
        "contact_off_normal_impulse_ns": 0.,
        "contact_off_tangential_impulse_ns": 0.,
        "instantaneous_yaw_rate_change_rad_s": jump.tolist(),
        "first_post_contact_sample_s": on[0, index, 0],
        "first_post_contact_on_yaw_rate_rad_s": on[:, index, 6].tolist(),
        "first_post_contact_off_yaw_rate_rad_s": off[:, index, 6].tolist(),
        "first_post_contact_on_minus_off_rad_s": r_difference[:, index].tolist(),
        "peak_absolute_sampled_yaw_rate_difference_rad_s": np.max(np.abs(r_difference), axis=1).tolist(),
        "terminal_on_minus_off_yaw_rate_rad_s": r_difference[:, -1].tolist(),
    }


def print_result(number, rows, pair, events):
    yaw = [round(float(p3.peak_abs(np.degrees(car[:, 3]))), 3) for car in rows]
    print(number, json.dumps(pair), "peak yaw deg:", yaw,
          "first impact:", json.dumps(events[:1]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", nargs="+", type=int, choices=tuple(CASES),
                        help="Print selected 1200 Hz diagnostics without writing artifacts")
    args = parser.parse_args()
    if args.inspect:
        for number in args.inspect:
            rows, _, events = simulate(CASES[number])
            print_result(number, rows, pair_metrics(rows, events), events)
        return

    started = time.perf_counter()
    output = Path(__file__).resolve().parent
    events = {}
    tracks = {}
    with tempfile.TemporaryDirectory(prefix=".motion-", dir=output) as directory:
        stage = Path(directory)
        for number, drivers in CASES.items():
            rows, diagnostics, hits = simulate(drivers)
            fine, _, fine_hits = simulate(drivers, hz=p3.HZ * 2)
            pair = pair_metrics(rows, hits)
            key = str(number)
            events[key] = hits
            tracks[key] = {
                "scenario": LABELS[number],
                "drivers": dict(zip("ab", map(asdict, drivers))),
                "pair": pair,
                "vehicle": {car: p3.basic_stats(data, diag)
                            for car, data, diag in zip("ab", rows, diagnostics)},
                "validation": validate_pair(number, rows, pair, hits),
                "half_step": half_step_evidence(number, rows, fine, hits, fine_hits),
                "files": {},
            }
            for car, data, diag in zip("ab", rows, diagnostics):
                path = stage / f"{number}{car}.csv"
                digest, checks = write_csv(path, data, diag)
                tracks[key]["files"][path.name] = {"sha256": digest, "validation": checks}
            print_result(number, rows, pair, hits)

        events["5"] = events["6"]
        tracks["5"] = {**tracks["6"], "scenario": LABELS[5], "same_trajectory_as": "6", "files": {}}
        for car in "ab":
            name = f"5{car}.csv"
            (stage / name).write_bytes((stage / f"6{car}.csv").read_bytes())
            tracks["5"]["files"][name] = tracks["6"]["files"][f"6{car}.csv"]

        off, off_diagnostics, off_hits = simulate(CASES[6], contact=False)
        fine_off, _, fine_off_hits = simulate(CASES[6], contact=False, hz=p3.HZ * 2)
        pair_off = pair_metrics(off, off_hits)
        events["6-off"] = off_hits
        tracks["6-off"] = {
            "scenario": LABELS["6-off"],
            "same_drivers_as": "6",
            "pair": pair_off,
            "vehicle": {car: p3.basic_stats(data, diag)
                        for car, data, diag in zip("ab", off, off_diagnostics)},
            "half_step": half_step_evidence("6-off", off, fine_off, off_hits, fine_off_hits),
            "comparison_to_6": counterfactual_evidence(rows, off, events["6"][0], pair_off),
            "files": {},
        }
        for car, data, diag in zip("ab", off, off_diagnostics):
            path = stage / f"6{car}-off.csv"
            digest, checks = write_csv(path, data, diag)
            tracks["6-off"]["files"][path.name] = {"sha256": digest, "validation": checks}
        print_result("6-off", off, pair_off, off_hits)

        report = {
            "sampling_hz": p3.HZ, "half_step_hz": p3.HZ * 2, "duration_seconds": p3.DURATION,
            "rows_per_csv": len(p3.TIMES), "schema": p3.HEADER.split(","),
            "p3_source_sha256": sha256(P3_SOURCE.read_bytes()).hexdigest(),
            "numpy_version": np.__version__, "python_version": sys.version.split()[0],
            "body": {"length_m": LENGTH, "width_m": WIDTH, "corner_radius_m": CORNER_RADIUS,
                     "axle_midpoint_forward_of_cg_m": AXLE_MIDPOINT, "mass_kg": p3.MASS,
                     "yaw_inertia_kg_m2": p3.YAW_INERTIA, "wheelbase_m": p3.WHEELBASE,
                     "track_m": p3.TRACK, "effective_tire_radius_m": p3.RADIUS, "restitution": RESTITUTION,
                     "contact_friction_coefficient": FRICTION},
            "execution_seconds": round(time.perf_counter() - started, 3),
            "tracks": dict(sorted(tracks.items())),
        }
        for name, payload in (("events.json", dict(sorted(events.items()))), ("summary.json", report)):
            (stage / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for artifact in stage.iterdir():
            artifact.replace(output / artifact.name)


if __name__ == "__main__":
    main()
