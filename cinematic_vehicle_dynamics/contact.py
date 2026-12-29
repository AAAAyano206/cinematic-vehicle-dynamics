"""Two vehicle controllers, rounded footprint distances and event sub-stepping."""

import math
from dataclasses import dataclass

import numpy as np

from . import chassis as p3

LENGTH = 4.60
WIDTH = 1.86
AXLE_MIDPOINT = 0.168
CORNER_RADIUS = 0.22
RESTITUTION = 0.35
FRICTION = 0.30
# The silhouette is centered on the axle midpoint, which lies ahead of the CG.
CORE = np.array([LENGTH / 2 - CORNER_RADIUS, WIDTH / 2 - CORNER_RADIUS])
LOOKUP_MARGIN = 0.06
TIME_TOLERANCE = 1e-8


@dataclass(frozen=True)
class Driver:
    x: float
    y: float
    speed: float
    throttle: float
    # Open-loop knots: seconds, front-wheel steering in degrees.
    steering: tuple = ((0.0, 0.0), (4.0, 0.0))
    # Optional position-following targets: start, finish, world Y, in seconds/m.
    lanes: tuple = ()
    # Optional longitudinal knots: seconds, throttle, service brake.
    pedal: tuple = ()


def initialize(driver):
    state = np.zeros(23)
    state[:2] = driver.x, driver.y
    state[3] = driver.speed
    state[6:10] = driver.speed / p3.RADIUS
    downforce = 0.43 * driver.speed**2
    state[14] = -0.0000007 * downforce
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
    maneuver = p3.Maneuver(
        "",
        driver.speed,
        tuple((t, steer, driver.throttle, 0.0, 0.0) for t, steer in driver.steering),
    )
    commands = p3.command_curve(maneuver, times)
    if driver.pedal:
        pedals = p3.Maneuver(
            "",
            driver.speed,
            tuple((t, 0.0, throttle, brake, 0.0) for t, throttle, brake in driver.pedal),
        )
        commands[:, 1:] = p3.command_curve(pedals, times)[:, 1:]
    reference = np.zeros((len(times), 3))
    reference[:, 0] = driver.y
    previous = driver.y
    for start, finish, target in driver.lanes:
        duration = finish - start
        progress = np.clip((times - start) / duration, 0, 1)
        change = target - previous
        # Quintic transition with zero speed and acceleration at the boundaries.
        reference[:, 0] += change * progress**3 * (10 - 15 * progress + 6 * progress**2)
        reference[:, 1] += change / duration * 30 * progress**2 * (1 - progress) ** 2
        reference[:, 2] += (
            change / duration**2 * 60 * progress * (1 - progress) * (1 - 2 * progress)
        )
        previous = target
    return commands, reference if driver.lanes else None


def slope(state, command, reference):
    if reference is not None:
        y, speed, accel = reference
        world_vy = rotate(state[2], state[3:5])[1]
        target_ay = np.clip(accel + 10.0 * (y - state[1]) + 5.8 * (speed - world_vy), -7.0, 7.0)
        command = command.copy()
        command[0] = target_ay * (p3.WHEELBASE / state[3] ** 2 - 0.0008) - 0.021 * state[5]
    return p3.derivative(state, command, 0.0, 0.0)


def footprint(state):
    c, s = math.cos(state[2]), math.sin(state[2])
    axes = np.array([[c, s], [-s, c]])
    return state[:2] + AXLE_MIDPOINT * axes[0], axes


def closest_vertices(center, axes, other_center, other_axes):
    offsets = CORE * np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    vertices = center + offsets @ axes
    local = (vertices - other_center) @ other_axes.T
    closest = other_center + np.clip(local, -CORE, CORE) @ other_axes
    distances = np.sum((vertices - closest) ** 2, axis=1)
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
        return (
            float(gaps[axis] - 2 * CORNER_RADIUS),
            axes[axis] * math.copysign(1, projection[axis]),
            (ca + cb) / 2,
        )
    distance_a, qa, qb = closest_vertices(ca, axes_a, cb, axes_b)
    distance_b, qb_other, qa_other = closest_vertices(cb, axes_b, ca, axes_a)
    if distance_b < distance_a:
        qa, qb = qa_other, qb_other
    distance = math.sqrt(min(distance_a, distance_b))
    normal = (qa - qb) / distance
    return distance - 2 * CORNER_RADIUS, normal, (qa + qb) / 2


def integrate(state, commands, reference, index, dt, first=0.0, last=1.0):
    def at(fraction):
        if fraction == 0.0:
            return commands[index], None if reference is None else reference[index]
        if fraction == 0.5:
            return commands[index + 1], None if reference is None else reference[index + 1]
        offset = int(fraction >= 0.5)
        weight = 2 * fraction - offset
        command = (1 - weight) * commands[index + offset] + weight * commands[index + offset + 1]
        target = (
            None
            if reference is None
            else ((1 - weight) * reference[index + offset] + weight * reference[index + offset + 1])
        )
        return command, target

    span = dt * (last - first)
    midpoint = state + 0.5 * span * slope(state, *at(first))
    return state + span * slope(midpoint, *at((first + last) / 2))
