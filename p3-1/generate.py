#!/usr/bin/env python3
"""Integrate the six Vector vehicle tracks and validate their exported CSVs."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import time

import numpy as np


HZ = 1200
DURATION = 4
DT = 1 / HZ
TIMES = np.arange(DURATION * HZ + 1) / HZ
HEADER = "t,x,y,yaw,vx,vy,r,steer,fl,fr,rl,rr,pitch,roll,z,lf,rf,lr,rrload"

WHEELBASE = 2.80
TRACK = 1.72
RADIUS = 0.330
MASS = 1550.0
GRAVITY = 9.81
CG_HEIGHT = 0.48
FRONT_WEIGHT = 0.44
YAW_INERTIA = 2390.0
WHEEL_INERTIA = 1.65
WHEEL_X = np.array([1 - FRONT_WEIGHT, 1 - FRONT_WEIGHT, -FRONT_WEIGHT, -FRONT_WEIGHT]) * WHEELBASE
WHEEL_Y = np.array([0.5, -0.5, 0.5, -0.5]) * TRACK
STATIC_LOAD = MASS * GRAVITY / 2 * np.array([FRONT_WEIGHT] * 2 + [1 - FRONT_WEIGHT] * 2)
AERO_SHARE = np.array([0.20, 0.20, 0.30, 0.30])
MU = np.array([1.12, 1.12, 1.11, 1.11])
LAT_STIFFNESS = np.array([52000.0, 52000.0, 56000.0, 56000.0])
LONG_STIFFNESS = 70000.0
LOAD_FLOOR = 300.0


@dataclass(frozen=True)
class Maneuver:
    label: str
    initial_speed: float
    # Seconds, road-wheel steer in degrees, drive, service brake, rear brake
    controls: tuple
    # Stabilizing steering feedback enters smoothly after the open-loop pulse.
    recovery: tuple = (4.0, 4.1)
    exit_heading_deg: float = 0.0


MANEUVERS = {
    1: Maneuver("accelerate_then_brake", 11.0, (
        (0, 0, .18, 0, 0), (.25, 0, 1, 0, 0), (1.85, 0, 1, 0, 0),
        (2.10, 0, 0, 0, 0), (2.36, 0, 0, 1, 0), (3.58, 0, 0, 1, 0),
        (3.88, 0, 0, .14, 0), (4, 0, 0, 0, 0),
    )),
    2: Maneuver("medium_speed_left_and_unwind", 16.0, (
        (0, 0, .12, 0, 0), (.48, 0, .12, 0, 0), (.88, 2.95, .16, 0, 0),
        (1.35, 2.95, .16, 0, 0), (1.87, 0, .12, 0, 0), (4, 0, .12, 0, 0),
    )),
    3: Maneuver("oversteer_countersteer_recovery", 23.0, (
        (0, 0, .12, 0, 0), (.64, 0, .12, 0, 0), (.85, 6.3, 0, 0, .85),
        (1.23, 6.3, 0, 0, 1), (1.335, 0, 0, 0, 0), (1.54, 0, .25, 0, 0),
        (4, 0, .36, 0, 0),
    ), (1.05, 1.12), 0.0),
    4: Maneuver("high_speed_straight", 100 / 3.6, (
        (0, 0, .95, 0, 0), (.2, 0, 1, 0, 0), (4, 0, 1, 0, 0),
    )),
    6: Maneuver("accelerate_brake_drift_recover", 24.0, (
        (0, 0, .27, 0, 0), (.30, 0, 1, 0, 0), (.73, 0, 1, 0, 0),
        (.94, 2.88, 0, .94, 0), (1.19, 6.6, 0, .94, .60),
        (1.70, 6.6, 0, .08, 1), (1.805, 0, 0, 0, 0), (2.06, 0, .30, 0, 0),
        (2.66, 0, .90, 0, 0), (4, 0, .90, 0, 0),
    ), (1.39, 1.46), 0.0),
}


def smooth_step(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def command_curve(maneuver, times):
    knots = np.array(maneuver.controls)
    index = np.clip(np.searchsorted(knots[:, 0], times, side="right") - 1, 0, len(knots) - 2)
    start, end = knots[index], knots[index + 1]
    fraction = smooth_step((times - start[:, 0]) / (end[:, 0] - start[:, 0]))[:, None]
    commands = start[:, 1:] + (end[:, 1:] - start[:, 1:]) * fraction
    commands[:, 0] = np.radians(commands[:, 0])
    return commands


def steering_target(command, blend, heading_target, state):
    _, _, yaw, vx, vy, yaw_rate = state[:6]
    # Align with the velocity vector while arresting yaw, then return to heading.
    beta = np.arctan2(vy, vx)
    correction = beta - .36 * yaw_rate - .24 * (yaw - heading_target)
    return np.clip((1 - blend) * command + blend * correction, -.47, .47)


def wheel_geometry(steer):
    angles = np.zeros(4)
    angles[:2] = np.arctan2(
        WHEELBASE * np.sin(steer),
        WHEELBASE * np.cos(steer) - WHEEL_Y[:2] * np.sin(steer),
    )
    return np.cos(angles), np.sin(angles)


def force_model(state, steer):
    _, _, _, vx, vy, yaw_rate = state[:6]
    omega = state[6:10]
    transfer_x, transfer_y = state[20:22]
    speed_squared = vx * vx + vy * vy
    downforce = .43 * speed_squared
    longitudinal_transfer = MASS * CG_HEIGHT / WHEELBASE * transfer_x
    lateral_transfer = MASS * CG_HEIGHT / TRACK * transfer_y
    loads = STATIC_LOAD + AERO_SHARE * downforce
    loads += np.array([-.5, -.5, .5, .5]) * longitudinal_transfer
    loads += np.array([-.49, .49, -.51, .51]) * lateral_transfer

    cos_steer, sin_steer = wheel_geometry(steer)
    contact_x = vx - yaw_rate * WHEEL_Y
    contact_y = vy + yaw_rate * WHEEL_X
    wheel_vx = cos_steer * contact_x + sin_steer * contact_y
    wheel_vy = -sin_steer * contact_x + cos_steer * contact_y
    slip_ratio = (RADIUS * omega - wheel_vx) / np.maximum(wheel_vx, 4)
    slip_tangent = wheel_vy / np.maximum(wheel_vx, 4)

    capacity = MU * loads * (np.maximum(loads, LOAD_FLOOR) / STATIC_LOAD) ** -.11
    demand_x = LONG_STIFFNESS * slip_ratio
    demand_y = -LAT_STIFFNESS * slip_tangent
    combined = np.hypot(demand_x, demand_y) / capacity
    # Smooth saturation, followed by a lower sliding-friction plateau.
    sliding = .76 + .24 * np.exp(-.12 * np.maximum(combined - 1, 0) ** 2)
    efficiency = sliding * np.tanh(combined) / np.maximum(combined, 1e-10)
    tire_x = demand_x * efficiency
    tire_y = demand_y * efficiency
    body_x = cos_steer * tire_x - sin_steer * tire_y
    body_y = sin_steer * tire_x + cos_steer * tire_y

    speed = np.sqrt(speed_squared)
    aero_drag = .41 * speed
    rolling_drag = .010 * MASS * GRAVITY
    ax = (body_x.sum() - aero_drag * vx - rolling_drag) / MASS
    ay = (body_y.sum() - aero_drag * vy) / MASS
    yaw_accel = (WHEEL_X @ body_y - WHEEL_Y @ body_x) / YAW_INERTIA
    return ax, ay, yaw_accel, tire_x, tire_y, slip_ratio, loads, capacity, downforce


def derivative(state, command, blend, heading_target, details=False):
    _, _, yaw, vx, vy, yaw_rate = state[:6]
    pitch, pitch_rate, roll, roll_rate, heave, heave_rate = state[14:20]
    steer = state[22]
    ax, ay, yaw_accel, tire_x, tire_y, slip, loads, capacity, downforce = force_model(state, steer)
    if details:
        return steer, ax, ay, slip, loads, np.hypot(tire_x, tire_y) / capacity

    _, throttle, service_brake, rear_brake = command
    # Rear drive. Service brake uses front bias. The independent rear brake
    # briefly raises the rear slip setpoint during the oversteer maneuvers.
    drive_force = min(9350.0, 243000.0 / max(vx, 6.0))
    drive_torque = .5 * drive_force * RADIUS * throttle
    drive = np.array([0, 0, drive_torque, drive_torque]) * (1 - smooth_step((slip - .095) / .095))
    brake_request = np.array([2800, 2800, 1560, 1560]) * service_brake
    brake_request[2:] += 4400 * rear_brake
    brake_threshold = np.array([.087, .087, .090, .090])
    brake_threshold[2:] += .26 * rear_brake
    brake = brake_request * (1 - smooth_step((-slip - brake_threshold) / .065))
    omega_dot = (drive - brake - RADIUS * tire_x) / WHEEL_INERTIA

    # Sprung-body modes. These are second-order states driven by tire forces,
    # with compression in heave derived from the downforce and compliant roll.
    pitch_target = .0035 * ax - .0000007 * downforce
    roll_target = .0055 * ay
    heave_target = -downforce / 94000 - .004 * (ax / GRAVITY) ** 2 - .008 * (ay / GRAVITY) ** 2
    pitch_accel = 11.5 ** 2 * (pitch_target - pitch) - 2 * .78 * 11.5 * pitch_rate
    roll_accel = 10.0 ** 2 * (roll_target - roll) - 2 * .76 * 10.0 * roll_rate
    heave_accel = 16.0 ** 2 * (heave_target - heave) - 2 * .80 * 16.0 * heave_rate

    result = np.empty_like(state)
    result[:6] = (
        np.cos(yaw) * vx - np.sin(yaw) * vy,
        np.sin(yaw) * vx + np.cos(yaw) * vy,
        yaw_rate, ax + yaw_rate * vy, ay - yaw_rate * vx, yaw_accel,
    )
    result[6:10] = omega_dot
    result[10:14] = state[6:10]
    result[14:20] = pitch_rate, pitch_accel, roll_rate, roll_accel, heave_rate, heave_accel
    result[20:22] = (np.array([ax, ay]) - state[20:22]) / .055
    target = steering_target(command[0], blend, heading_target, state)
    max_steering_rate = np.radians(145)
    result[22] = np.clip((target - steer) / .035, -max_steering_rate, max_steering_rate)
    return result


def simulate(maneuver, dt=DT):
    times = np.arange(round(DURATION / dt) + 1) * dt
    half_step_times = np.arange(2 * len(times) - 1) * (.5 * dt)
    commands = command_curve(maneuver, half_step_times)
    recovery_start, recovery_end = maneuver.recovery
    recovery = smooth_step((half_step_times - recovery_start) / (recovery_end - recovery_start))
    heading = np.radians(maneuver.exit_heading_deg)
    state = np.zeros(23)
    state[3] = maneuver.initial_speed
    state[6:10] = maneuver.initial_speed / RADIUS
    # Start at aerodynamic ride-height equilibrium at the initial speed.
    initial_downforce = .43 * maneuver.initial_speed ** 2
    state[14] = -.0000007 * initial_downforce
    state[18] = -initial_downforce / 94000
    rows = np.empty((len(times), 19))
    diagnostics = np.empty((len(times), 10))
    for index, t in enumerate(times):
        start = 2 * index
        steer, ax, ay, slip, loads, utilization = derivative(
            state, commands[start], recovery[start], heading, details=True,
        )
        rows[index] = (
            t, *state[:6], steer, *state[10:14],
            state[14], state[16], state[18], *loads,
        )
        diagnostics[index] = ax, ay, *slip, *utilization
        if index + 1 < len(times):
            # Explicit midpoint on the fully coupled planar and wheel dynamics.
            slope = derivative(state, commands[start], recovery[start], heading)
            mid = state + .5 * dt * slope
            state += dt * derivative(mid, commands[start + 1], recovery[start + 1], heading)
    return rows, diagnostics


def basic_stats(rows, diagnostics):
    t, _, y, yaw, vx, vy, rate, steer = rows[:, :8].T
    beta = np.degrees(np.arctan2(vy, vx))
    speed = np.hypot(vx, vy)
    ax, ay = diagnostics[:, :2].T
    peak = int(np.argmax(np.abs(beta)))
    return {
        "speed_start_kmh": speed[0] * 3.6,
        "speed_min_kmh": speed.min() * 3.6,
        "speed_max_kmh": speed.max() * 3.6,
        "speed_end_kmh": speed[-1] * 3.6,
        "yaw_peak_abs_deg": np.max(np.abs(np.degrees(yaw))),
        "yaw_end_deg": np.degrees(yaw[-1]),
        "y_peak_abs_m": np.max(np.abs(y)),
        "beta_peak_deg": beta[peak],
        "beta_peak_s": t[peak],
        "beta_end_deg": beta[-1],
        "yaw_rate_peak_abs_deg_s": np.max(np.abs(np.degrees(rate))),
        "steer_min_deg": np.degrees(steer.min()),
        "steer_max_deg": np.degrees(steer.max()),
        "ax_min_ms2": ax.min(),
        "ax_max_ms2": ax.max(),
        "ay_peak_abs_ms2": np.max(np.abs(ay)),
        "tire_utilization_max": diagnostics[:, 6:].max(),
        "front_slip_peak_abs": np.max(np.abs(diagnostics[:, 2:4])),
        "rear_slip_peak_abs": np.max(np.abs(diagnostics[:, 4:6])),
        "load_min_n": rows[:, 15:].min(),
        "load_max_n": rows[:, 15:].max(),
        "pitch_min_deg": np.degrees(rows[:, 12].min()),
        "pitch_max_deg": np.degrees(rows[:, 12].max()),
        "roll_peak_abs_deg": np.max(np.abs(np.degrees(rows[:, 13]))),
        "heave_min_m": rows[:, 14].min(),
        "heave_max_m": rows[:, 14].max(),
    }


def peak_abs(values):
    return float(np.max(np.abs(values)))


def validate(number, rows, diagnostics, fine_rows):
    t, x, y, yaw, vx, vy, yaw_rate, steer = rows[:, :8].T
    phases = rows[:, 8:12]
    pitch, roll, heave = rows[:, 12:15].T
    loads = rows[:, 15:19]
    ax, ay = diagnostics[:, :2].T
    speed = np.hypot(vx, vy)
    beta = np.degrees(np.arctan2(vy, vx))
    omega = np.gradient(phases, DT, axis=0, edge_order=2)
    steer_rate = np.gradient(steer, DT, edge_order=2)
    delta = np.arctan2(
        WHEELBASE * np.sin(steer[:, None]),
        WHEELBASE * np.cos(steer[:, None]) - WHEEL_Y * np.sin(steer[:, None]),
    )
    delta[:, 2:] = 0
    projected_speed = np.cos(delta) * (vx[:, None] - yaw_rate[:, None] * WHEEL_Y)
    projected_speed += np.sin(delta) * (vy[:, None] + yaw_rate[:, None] * WHEEL_X)
    slip_from_phase = (RADIUS * omega - projected_speed) / np.maximum(projected_speed, 4)
    derivatives = np.gradient(rows[:, 1:7], DT, axis=0, edge_order=2)
    world_x = np.cos(yaw) * vx - np.sin(yaw) * vy
    world_y = np.sin(yaw) * vx + np.cos(yaw) * vy
    downforce = .43 * speed ** 2
    front_load_offset = loads[:, :2].sum(axis=1) - MASS * GRAVITY * FRONT_WEIGHT - .4 * downforce
    fine = fine_rows[::2]
    checks = {
        "csv_finite_4801x19": rows.shape == (4801, 19) and np.isfinite(rows).all(),
        "inclusive_1200_hz": t[0] == 0 and t[-1] == 4 and peak_abs(t - TIMES) < 5.1e-10,
        "initial_origin_and_wheel_phases": peak_abs(rows[0, [1, 2, 3, 8, 9, 10, 11]]) < 1e-9,
        "forward_and_each_wheel_strictly_increasing": np.all(vx > 0) and np.all(np.diff(phases, axis=0) > 0),
        "positive_load_and_tire_envelope": loads.min() > LOAD_FLOOR and diagnostics[:, 6:].max() <= 1,
        "bounded_longitudinal_slip": peak_abs(slip_from_phase[:, :2]) <= .16
        and peak_abs(slip_from_phase[:, 2:]) <= .43,
        "suspension_envelope_and_steer_rate": peak_abs(np.degrees(pitch)) < 3
        and peak_abs(np.degrees(roll)) < 4 and peak_abs(heave) < .02
        and peak_abs(np.degrees(steer_rate)) < 145.1,
    }
    residuals = {
        "world_velocity_max_error_ms": peak_abs(derivatives[:, :2] - np.column_stack((world_x, world_y))),
        "yaw_rate_max_error_rad_s": peak_abs(derivatives[:, 2] - yaw_rate),
        "body_acceleration_max_error_ms2": peak_abs(derivatives[:, 3:5] - np.column_stack((
            ax + yaw_rate * vy, ay - yaw_rate * vx,
        ))),
        "wheel_phase_slip_max_error": peak_abs(slip_from_phase - diagnostics[:, 2:6]),
        "vertical_force_balance_max_error_n": peak_abs(loads.sum(axis=1) - MASS * GRAVITY - downforce),
        "half_step_position_max_error_m": peak_abs(rows[:, 1:3] - fine[:, 1:3]),
        "half_step_yaw_max_error_deg": peak_abs(np.degrees(yaw - fine[:, 3])),
        "half_step_wheel_phase_max_error_rad": peak_abs(phases - fine[:, 8:12]),
    }
    residual_limits = {
        "world_velocity_max_error_ms": .001,
        "yaw_rate_max_error_rad_s": .002,
        "body_acceleration_max_error_ms2": .18,
        "wheel_phase_slip_max_error": .003,
        "vertical_force_balance_max_error_n": .001,
        "half_step_position_max_error_m": .01,
        "half_step_yaw_max_error_deg": .06,
        "half_step_wheel_phase_max_error_rad": .08,
    }
    checks.update({key: value < residual_limits[key] for key, value in residuals.items()})

    peak_accel = int(np.argmax(ax))
    hard_brake = int(np.argmin(ax))
    brake_window = (t >= t[hard_brake] - .07) & (t <= t[hard_brake] + .21)
    if number in (1, 6):
        checks["acceleration_then_hard_brake"] = (
            peak_accel < hard_brake and ax[peak_accel] > 4 and ax[hard_brake] < -8
        )
        checks["weight_transfer_and_pitch_direction"] = (
            front_load_offset[peak_accel + int(.055 * HZ)] < -350
            and front_load_offset[brake_window].max() > 900
            and pitch[(t > .3) & (t < t[hard_brake])].max() > np.radians(.3)
            and pitch[brake_window].min() < np.radians(-.8)
        )
    if number in (2, 3, 6):
        checks["heading_and_lateral_bounds"] = peak_abs(np.degrees(yaw)) <= 23 and peak_abs(y) <= 16
    if number == 2:
        left_turn = yaw_rate > .1
        checks["left_turn_unwind_and_outer_wheel_lead"] = (
            np.degrees(steer.max()) > 2 and np.degrees(yaw[-1]) > 10
            and abs(steer[-1]) < 1e-6 and abs(yaw_rate[-1]) < 1e-4
            and np.all(omega[left_turn, 1] > omega[left_turn, 0])
            and np.all(omega[left_turn, 3] > omega[left_turn, 2])
            and roll[left_turn].max() > np.radians(1)
            and np.all(loads[left_turn, 1] > loads[left_turn, 0])
            and np.all(loads[left_turn, 3] > loads[left_turn, 2])
        )
    if number in (3, 6):
        beta_peak = int(np.argmin(beta))
        countersteer = int(np.argmin(steer))
        checks["controlled_oversteer_and_countersteer"] = (
            -23 <= beta[beta_peak] <= -14 and 0.15 < t[countersteer] - t[int(np.argmax(steer))] < .8
            and np.degrees(steer[countersteer]) < -8
            and abs(beta[-1]) < 1 and abs(np.degrees(yaw_rate[-1])) < 6
            and slip_from_phase[:, 2:].min() < -.25
        )
        if number == 6:
            checks["brake_then_drift_then_reaccelerate"] = (
                hard_brake < beta_peak < int(np.argmin(speed)) < len(t) - HZ
                and speed[-1] - speed.min() > 6 and ax[t > 2.8].max() > 3
            )
    if number == 4:
        checks["straight_100_to_155_kmh"] = (
            abs(speed[0] * 3.6 - 100) < 1e-6
            and 154.5 <= speed[-1] * 3.6 <= 155.5
            and peak_abs(y) < 1e-7 and peak_abs(yaw) < 1e-7
            and peak_abs(phases[:, 0] - phases[:, 1]) < 1e-7
            and peak_abs(phases[:, 2] - phases[:, 3]) < 1e-7
        )

    stats = basic_stats(rows, diagnostics)
    stats.update({
        "distance_x_m": x[-1],
        "y_end_m": y[-1],
        "speed_min_s": t[int(np.argmin(speed))],
        "speed_max_s": t[int(np.argmax(speed))],
        "countersteer_peak_s": t[int(np.argmin(steer))] if number in (3, 6) else None,
        "ax_min_s": t[hard_brake],
        "ax_max_s": t[peak_accel],
        "steer_rate_peak_abs_deg_s": peak_abs(np.degrees(steer_rate)),
        "rear_slip_min": diagnostics[:, 4:6].min(),
        "rear_slip_max": diagnostics[:, 4:6].max(),
        "wheel_phase_end_rad": dict(zip(("fl", "fr", "rl", "rr"), map(float, phases[-1]))),
    })
    failed = [key for key, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"{number}.csv did not pass {failed}. Metrics: {stats}; residuals: {residuals}")
    return {
        "metrics": stats,
        "validation": {key: bool(passed) for key, passed in checks.items()},
        "residuals": residuals,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    tracks = {}
    with tempfile.TemporaryDirectory(prefix=".motion-", dir=args.output_dir) as directory:
        stage = Path(directory)
        for number, maneuver in MANEUVERS.items():
            rows, diagnostics = simulate(maneuver)
            fine_rows, _ = simulate(maneuver, dt=DT / 2)
            artifact = stage / f"{number}.csv"
            np.savetxt(artifact, rows, delimiter=",", header=HEADER, comments="", fmt="%.9f")
            with artifact.open() as file:
                if file.readline().rstrip("\n") != HEADER:
                    raise ValueError(f"Unexpected header in {artifact.name}")
                reloaded = np.loadtxt(file, delimiter=",")
            if not np.allclose(reloaded, rows, rtol=0, atol=5.1e-10):
                raise ValueError(f"Numeric round-trip failed for {artifact.name}")
            tracks[str(number)] = validate(number, reloaded, diagnostics, fine_rows)
            tracks[str(number)]["maneuver"] = maneuver.label
            tracks[str(number)]["sha256"] = sha256(artifact.read_bytes()).hexdigest()

        combined = (stage / "6.csv").read_bytes()
        (stage / "5.csv").write_bytes(combined)
        # Copy the already validated data so every consumer addresses a real CSV.
        tracks["5"] = {
            **tracks["6"],
            "maneuver": "camera_variant_of_6",
            "same_trajectory_as": "6.csv",
        }
        report = {
            "sampling_hz": HZ,
            "seconds": DURATION,
            "rows_per_csv": len(TIMES),
            "schema": HEADER.split(","),
            "geometry": {"wheelbase_m": WHEELBASE, "track_m": TRACK, "effective_radius_m": RADIUS},
            "mass_kg": MASS,
            "numpy_version": np.__version__,
            "execution_seconds": round(time.perf_counter() - started, 3),
            "unique_simulations": len(MANEUVERS),
            "half_step_verification_hz": HZ * 2,
            "checks_passed": True,
            "tracks": dict(sorted(tracks.items())),
        }
        (stage / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        for name in (*(f"{number}.csv" for number in range(1, 7)), "summary.json"):
            (stage / name).replace(args.output_dir / name)
    print(f"Validated six CSVs ({len(TIMES)} rows each) in {report['execution_seconds']:.3f} s")


if __name__ == "__main__":
    main()
