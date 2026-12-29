"""Four-wheel tire, suspension, load-transfer and body-rate model."""

from dataclasses import dataclass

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
    correction = beta - 0.36 * yaw_rate - 0.24 * (yaw - heading_target)
    return np.clip((1 - blend) * command + blend * correction, -0.47, 0.47)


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
    downforce = 0.43 * speed_squared
    longitudinal_transfer = MASS * CG_HEIGHT / WHEELBASE * transfer_x
    lateral_transfer = MASS * CG_HEIGHT / TRACK * transfer_y
    loads = STATIC_LOAD + AERO_SHARE * downforce
    loads += np.array([-0.5, -0.5, 0.5, 0.5]) * longitudinal_transfer
    loads += np.array([-0.49, 0.49, -0.51, 0.51]) * lateral_transfer

    cos_steer, sin_steer = wheel_geometry(steer)
    contact_x = vx - yaw_rate * WHEEL_Y
    contact_y = vy + yaw_rate * WHEEL_X
    wheel_vx = cos_steer * contact_x + sin_steer * contact_y
    wheel_vy = -sin_steer * contact_x + cos_steer * contact_y
    slip_ratio = (RADIUS * omega - wheel_vx) / np.maximum(wheel_vx, 4)
    slip_tangent = wheel_vy / np.maximum(wheel_vx, 4)

    capacity = MU * loads * (np.maximum(loads, LOAD_FLOOR) / STATIC_LOAD) ** -0.11
    demand_x = LONG_STIFFNESS * slip_ratio
    demand_y = -LAT_STIFFNESS * slip_tangent
    combined = np.hypot(demand_x, demand_y) / capacity
    # Smooth saturation, followed by a lower sliding-friction plateau.
    sliding = 0.76 + 0.24 * np.exp(-0.12 * np.maximum(combined - 1, 0) ** 2)
    efficiency = sliding * np.tanh(combined) / np.maximum(combined, 1e-10)
    tire_x = demand_x * efficiency
    tire_y = demand_y * efficiency
    body_x = cos_steer * tire_x - sin_steer * tire_y
    body_y = sin_steer * tire_x + cos_steer * tire_y

    speed = np.sqrt(speed_squared)
    aero_drag = 0.41 * speed
    rolling_drag = 0.010 * MASS * GRAVITY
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
    drive_torque = 0.5 * drive_force * RADIUS * throttle
    drive = np.array([0, 0, drive_torque, drive_torque]) * (1 - smooth_step((slip - 0.095) / 0.095))
    brake_request = np.array([2800, 2800, 1560, 1560]) * service_brake
    brake_request[2:] += 4400 * rear_brake
    brake_threshold = np.array([0.087, 0.087, 0.090, 0.090])
    brake_threshold[2:] += 0.26 * rear_brake
    brake = brake_request * (1 - smooth_step((-slip - brake_threshold) / 0.065))
    omega_dot = (drive - brake - RADIUS * tire_x) / WHEEL_INERTIA

    # Sprung-body modes. These are second-order states driven by tire forces,
    # with compression in heave derived from the downforce and compliant roll.
    pitch_target = 0.0035 * ax - 0.0000007 * downforce
    roll_target = 0.0055 * ay
    heave_target = -downforce / 94000 - 0.004 * (ax / GRAVITY) ** 2 - 0.008 * (ay / GRAVITY) ** 2
    pitch_accel = 11.5**2 * (pitch_target - pitch) - 2 * 0.78 * 11.5 * pitch_rate
    roll_accel = 10.0**2 * (roll_target - roll) - 2 * 0.76 * 10.0 * roll_rate
    heave_accel = 16.0**2 * (heave_target - heave) - 2 * 0.80 * 16.0 * heave_rate

    result = np.empty_like(state)
    result[:6] = (
        np.cos(yaw) * vx - np.sin(yaw) * vy,
        np.sin(yaw) * vx + np.cos(yaw) * vy,
        yaw_rate,
        ax + yaw_rate * vy,
        ay - yaw_rate * vx,
        yaw_accel,
    )
    result[6:10] = omega_dot
    result[10:14] = state[6:10]
    result[14:20] = pitch_rate, pitch_accel, roll_rate, roll_accel, heave_rate, heave_accel
    result[20:22] = (np.array([ax, ay]) - state[20:22]) / 0.055
    target = steering_target(command[0], blend, heading_target, state)
    max_steering_rate = np.radians(145)
    result[22] = np.clip((target - steer) / 0.035, -max_steering_rate, max_steering_rate)
    return result
