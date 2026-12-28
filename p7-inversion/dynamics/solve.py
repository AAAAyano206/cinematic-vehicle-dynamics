#!/usr/bin/env python3
"""Replay P6 through separation, then integrate A against a fixed curb and road."""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from math import atan2, cos, hypot, sin
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np

OUT = Path(__file__).resolve().parent
P6 = OUT.parents[1] / "2026-12-28-rupture"
RATE = 1200
SHIFT = 0.85
HANDOFF = 1.925
MASS = 1550.0
CG = 0.56
GRAVITY = 9.81
INERTIA = np.array([645.0, 2150.0, 2390.0])
WHEEL_X = np.array([1.568, 1.568, -1.232, -1.232])
WHEEL_Y = np.array([.86, -.86, .86, -.86])
STATIC_LOAD = MASS * GRAVITY * np.array([.22, .22, .28, .28])
TIRE_K = 285000.0
TIRE_C = 3400.0
TIRE_RADIUS = .33
TIRES = np.column_stack((WHEEL_X, WHEEL_Y, -CG - STATIC_LOAD / TIRE_K))
TRIP_POINTS = np.column_stack((WHEEL_X, WHEEL_Y * (1 + .10 / .86), np.full(4, -.43)))
SHELL = np.array([(x, y, z - CG) for x in (-1.92, 1.96)
                  for y in (-.93, .93) for z in (.28, .65)])
ROOF = np.array([(x, y, z - CG) for x, z in ((-1.10, 1.37), (.53, 1.42))
                 for y in (-.61, .61)])
GRAVITY_FORCE = np.array([0., 0., -MASS * GRAVITY])


@dataclass(frozen=True)
class Curb:
    x: float = 53.85
    y: float = -1.4990903721379054
    along: float = .981117198022133
    angle: float = .857332443079348
    bevel: float = .6602095478396529
    height: float = .37731352270115165
    stiffness: float = 1973653.8825630583
    damping: float = 11500.
    side: int = -1
    depth: float = .46701759108334673


@dataclass(frozen=True)
class Case:
    curb: Curb | None
    roof_yield: float = 27500.
    roof_mu: float = .21


CURB = Curb()
CASES = {
    31: Case(None),
    32: Case(CURB, roof_yield=np.inf),
    33: Case(CURB),
    34: Case(CURB, roof_mu=.13),
    35: Case(CURB, roof_mu=.30),
    36: Case(CURB, roof_mu=.20),
}


def rotation(yaw, pitch, roll):
    """Body +X forward, +Y left, +Z up. Pitch positive nose-up."""
    cy, sy, cp, sp, cr, sr = cos(yaw), sin(yaw), cos(pitch), sin(pitch), cos(roll), sin(roll)
    return np.array([
        [cy * cp, -cy * sp * sr - sy * cr, -cy * sp * cr + sy * sr],
        [sy * cp, -sy * sp * sr + cy * cr, -sy * sp * cr - cy * sr],
        [sp, cp * sr, cp * cr],
    ])


def replay():
    """Extend the verified P6 solver for the right edge of the shifted plate."""
    sys.dont_write_bytecode = True
    p6 = runpy.run_path(str(P6 / "side" / "solve.py"))
    solve = p6["simulate"]
    state = solve.__globals__
    driver, other = state["DRIVERS"]
    gain = json.loads((P6 / "search" / "history.json").read_text())["confirm"]["steer"]
    state["DRIVERS"] = (replace(driver, lanes=((.60, 1.82, -1.95 + gain), (1.82, 3.12, -3.85))), other)
    state["p3"].DURATION = 5
    tracks, _, structure, events, *_ = solve(False, RATE)
    stations = events[0]["contact_a_body_m"][0], events[0]["contact_b_body_m"][0]
    pulse = np.column_stack((structure[:, :3], np.tile(stations, (len(structure), 1))))
    arrays = {"a": tracks[0], "b": tracks[1], "structure": structure, "pulse": pulse}
    source_checks = {}
    for name, values in arrays.items():
        original = P6 / "search" / f"20{name}.csv"
        source = np.loadtxt(original, delimiter=",", skiprows=1)
        np.testing.assert_allclose(values[:len(source)], source, atol=5.1e-10, rtol=0)
        source_checks[name] = sha256(original.read_bytes()).hexdigest()

    start = round(SHIFT * RATE)
    stop = start + 4 * RATE + 1
    result = {key: values[start:stop].copy() for key, values in arrays.items()}
    for values in result.values():
        values[:, 0] = np.arange(4 * RATE + 1) / RATE
    return result, source_checks, events[0]


def curb_geometry(curb):
    """Face normal aimed out of the solid and positive station toward +X."""
    tangent = np.array([cos(curb.angle), -curb.side * sin(curb.angle), 0.])
    normal = np.array([-sin(curb.angle), -curb.side * cos(curb.angle), curb.bevel])
    normal /= np.linalg.norm(normal)
    origin = np.array([curb.x, curb.y, 0.])
    return origin, normal, tangent


def curb_contact(points, speeds, curb, origin, normal, tangent):
    # Finite prism. The closest supporting face supplies the contact normal.
    horizontal = np.array([normal[0], normal[1], 0.])
    horizontal /= np.linalg.norm(horizontal)
    up = np.array([0., 0., 1.])
    faces = np.array([normal, -horizontal, tangent, -tangent, up, -up])
    bounds = np.array([0., curb.depth, curb.along, curb.along, curb.height, .04])
    distances = (points - origin) @ faces.T - bounds
    nearest = distances.argmax(axis=1)
    gap = distances[np.arange(len(points)), nearest]
    directions = faces[nearest]
    approach = np.sum(speeds * directions, axis=1)
    load = (gap < 0.) * np.maximum(0., -curb.stiffness * gap - curb.damping * approach)
    return load, directions, gap


def ground_contact(points, speeds, stiffness, damping):
    compression = np.maximum(0., -points[:, 2])
    load = (compression > 0.) * np.maximum(0., stiffness * compression - damping * speeds[:, 2])
    return load, compression


def friction(speed, load, mu, transition=.2):
    magnitude = np.linalg.norm(speed, axis=1)
    return -speed * (mu * load / np.maximum(magnitude, transition))[:, None]


def degrees_continuous(angles, value):
    return value + (2 * np.pi) * round((angles - value) / (2 * np.pi))


def curb_vertices(curb):
    origin, _, tangent = curb_geometry(curb)
    inward = np.array([tangent[1], -tangent[0], 0.]) * -curb.side
    return np.array([
        origin + station * tangent
        + (curb.depth if back else curb.bevel * height) * inward + [0., 0., height]
        for height in (0., curb.height)
        for station, back in ((-curb.along, False), (curb.along, False),
                              (curb.along, True), (-curb.along, True))
    ])


def summarize(track, structure, ledger):
    def start_time(column):
        positive = structure[column > 0., 0]
        return float(positive[0]) if len(positive) else None

    travel = np.linalg.norm(np.diff(track[:, 1:3], axis=0), axis=1)
    return {
        **ledger,
        "first_car_load_s": start_time(structure[:, 6]),
        "first_curb_load_s": start_time(structure[:, 11]),
        "first_roof_load_s": start_time(structure[:, 9]),
        "maximum_absolute_euler_deg": dict(zip(
            ("yaw", "pitch", "roll"), np.rad2deg(abs(track[:, [3, 12, 13]])).max(axis=0))),
        "final_roll_deg": np.rad2deg(track[-1, 13]),
        "peak_roof_set_m": structure[:, 8].max(),
        "peak_roof_load_n": structure[:, 9].max(),
        "peak_curb_load_n": structure[:, 11].max(),
        "final_speed_m_s": np.linalg.norm(track[-1, 4:6]),
        "last_0_7_s_minimum_roof_load_n": structure[-841:, 9].min(),
        "last_0_7_s_travel_m": travel[-840:].sum(),
    }


def integrate(source, case, substeps=1, handoff=HANDOFF, roof_damping=6000.):
    result = source["a"].copy()
    count = len(result)
    structure = np.column_stack((source["structure"], np.zeros((count, 12))))
    if case.curb is None:
        return result, structure, {}

    case_curb = case.curb
    start = round((handoff - SHIFT) * RATE)
    before, row, after = result[start - 1:start + 2]
    pos = np.array([row[1], row[2], CG + row[14]])
    orientation = rotation(row[3], row[12], row[13])
    c, s = cos(row[3]), sin(row[3])
    velocity = np.array([c * row[4] - s * row[5], s * row[4] + c * row[5],
                         (after[14] - before[14]) * RATE / 2])
    omega_local = np.array([(after[13] - before[13]) * RATE / 2,
                            -(after[12] - before[12]) * RATE / 2, row[6]])
    momentum = orientation @ (INERTIA * omega_local)
    yaw, roll = row[[3, 13]]
    steer = row[7]
    phases = row[8:12].copy()
    wheel_rate = (after[8:12] - before[8:12]) * RATE / 2
    origin, normal, tangent = curb_geometry(case_curb)
    roof_set = np.zeros(len(ROOF))
    dt = 1 / (RATE * substeps)
    ledger = np.zeros(3)
    first_trip_point = None
    first_roof_point = None
    minimum_shell_height = 0.
    minimum_roof_height = 0.

    for step in range((count - 1 - start) * substeps + 1):
        omega = orientation @ ((orientation.T @ momentum) / INERTIA)
        roof_points = ROOF.copy()
        # Plastic return mapping uses the current stress-free roof geometry.
        roof_points[:, 2] -= roof_set
        arms = np.vstack((TIRES, SHELL, roof_points, TRIP_POINTS)) @ orientation.T
        points = arms + pos
        speeds = velocity + np.cross(omega, arms)

        tire_load, _ = ground_contact(points[:4], speeds[:4], TIRE_K, TIRE_C)
        forward = orientation[:2, 0] / max(np.linalg.norm(orientation[:2, 0]), .01)
        lateral = np.array([-forward[1], forward[0]])
        forward_speed = speeds[:4, :2] @ forward
        side_speed = speeds[:4, :2] @ lateral
        # Free rolling in the forward direction while tread faces the road.
        upright = np.clip(orientation[2, 2], 0., 1.)
        rolling = .018 + .55 * (1 - upright)
        tire_friction = -np.outer(np.clip(forward_speed, -1., 1.) * tire_load * rolling, forward)
        tire_friction += np.outer(-np.clip(side_speed * 3300., -.88 * tire_load, .88 * tire_load), lateral)
        tire_force = np.column_stack((tire_friction, tire_load))

        shell_load, _ = ground_contact(points[4:12], speeds[4:12], 670000., 9500.)
        shell_force = np.column_stack((friction(speeds[4:12, :2], shell_load, .31), shell_load))

        roof_section = slice(12, 16)
        roof_stiffness = 480000.
        trial = roof_stiffness * np.maximum(0., -points[roof_section, 2])
        # Axial roof intrusion reduces ground penetration by the projected local-up travel.
        projection = max(0., -orientation[2, 2])
        plastic = np.maximum(0., (trial - case.roof_yield - 170000. * roof_set)
                             / (roof_stiffness * projection + 170000.))
        plastic *= projection > .25
        plastic = np.minimum(plastic, .27 - roof_set)
        roof_set += plastic
        corrected = points[roof_section, 2] + projection * plastic
        roof_load = (corrected < 0.) * np.maximum(
            0., -roof_stiffness * corrected - roof_damping * speeds[roof_section, 2])
        roof_force = np.column_stack((friction(speeds[roof_section, :2], roof_load, case.roof_mu), roof_load))

        trip_points = points[16:]
        trip_load, directions, distance = curb_contact(trip_points, speeds[16:], case_curb, origin, normal, tangent)
        trip_force = trip_load[:, None] * directions

        forces = np.vstack((tire_force, shell_force, roof_force, trip_force))
        torques = np.cross(arms, forces)
        roof_slip = (np.linalg.norm(speeds[roof_section, :2], axis=1) @ roof_load
                     / max(roof_load.sum(), 1.))
        minimum_shell_height = min(minimum_shell_height, float(points[4:12, 2].min()))
        minimum_roof_height = min(minimum_roof_height, float(corrected.min()))
        if first_trip_point is None and trip_load.any():
            k = int(trip_load.argmax())
            first_trip_point = (trip_points[k] - distance[k] * directions[k]).tolist()
        if first_roof_point is None and roof_load.any():
            first_roof_point = points[12 + int(roof_load.argmax())].tolist()

        if step % substeps == 0:
            i = start + step // substeps
            yaw = degrees_continuous(yaw, atan2(orientation[1, 0], orientation[0, 0]))
            roll = degrees_continuous(roll, atan2(orientation[2, 1], orientation[2, 2]))
            pitch = atan2(orientation[2, 0], hypot(orientation[0, 0], orientation[1, 0]))
            c, s = cos(yaw), sin(yaw)
            result[i, 1:] = (
                *pos[:2], yaw, c * velocity[0] + s * velocity[1], -s * velocity[0] + c * velocity[1],
                (orientation[:, 2] @ omega) * cos(roll) / max(cos(pitch), .01)
                + (orientation[:, 1] @ omega) * sin(roll) / max(cos(pitch), .01),
                steer, *phases, pitch, roll, pos[2] - CG, *tire_load,
            )
            structure[i, 8:12] = roof_set.max(), roof_load.sum(), roof_slip, trip_load.sum()
            structure[i, 12:16] = roof_set
            structure[i, 16:20] = roof_load
        if step == (count - 1 - start) * substeps:
            break
        ledger += dt * np.array([trip_load.sum(), roof_load.sum(),
                                (torques[16:].sum(axis=0) @ orientation[:, 0])])
        # Semi-implicit translational and angular-momentum integration.
        drag = -.43 * np.linalg.norm(velocity[:2]) * np.r_[velocity[:2], 0.]
        velocity += dt * (forces.sum(axis=0) + GRAVITY_FORCE + drag) / MASS
        pos += dt * velocity
        momentum += dt * torques.sum(axis=0)
        omega = orientation @ ((orientation.T @ momentum) / INERTIA)
        wx, wy, wz = omega
        skew = np.array([[0., -wz, wy], [wz, 0., -wx], [-wy, wx, 0.]])
        angle = np.linalg.norm(omega) * dt
        a = dt * np.sinc(angle / np.pi)
        b = .5 * dt ** 2 * np.sinc(angle / (2 * np.pi)) ** 2
        orientation = (np.eye(3) + a * skew + b * (skew @ skew)) @ orientation
        # Only contacting tread approaches its rolling angular speed.
        wheel_rate += dt * (tire_load > 0.) * (forward_speed / TIRE_RADIUS - wheel_rate) * 24.
        phases += dt * wheel_rate
        steer *= np.exp(-2.5 * dt)

    return result, structure, {
        "curb_impulse_ns": ledger[0],
        "roof_impulse_ns": ledger[1],
        "curb_roll_angular_impulse_nms": ledger[2],
        "first_trip_point_world_m": first_trip_point,
        "first_roof_point_world_m": first_roof_point,
        "minimum_shell_z_m": minimum_shell_height,
        "minimum_corrected_roof_z_m": minimum_roof_height,
    }


def export(number, source, track, structure):
    for suffix, array in (("a", track), ("b", source["b"]),
                          ("pulse", source["pulse"]), ("structure", structure)):
        with (P6 / "search" / f"20{suffix}.csv").open() as original:
            header = original.readline().strip()
        if suffix == "structure":
            header += ",roof,load,slip,trip,roof_rl,roof_rr,roof_fl,roof_fr,load_rl,load_rr,load_fl,load_fr"
        name = OUT / f"{number}{suffix}.csv"
        pending = name.with_suffix(".csv.tmp")
        np.savetxt(pending, array, delimiter=",", header=header, comments="", fmt="%.9f")
        pending.replace(name)


if __name__ == "__main__":
    started = perf_counter()
    source, hashes, event = replay()
    results = {}
    for number, case in CASES.items():
        track, structure, ledger = integrate(source, case)
        export(number, source, track, structure)
        results[number] = {
            "roof_mu": case.roof_mu,
            "roof_yield_n": case.roof_yield if np.isfinite(case.roof_yield) else None,
            **summarize(track, structure, ledger),
        }
    (OUT / "metrics.json").write_text(json.dumps({
        "source_sha256": hashes,
        "simulation_hz": RATE,
        "frame_rate": 120,
        "time_advance_s": SHIFT,
        "p6_contact_s": event["t"] - SHIFT,
        "p6_contact_impulses_ns": [event["impulse_on_a_world_ns"], event["impulse_on_b_world_ns"]],
        "handoff_s": HANDOFF - SHIFT,
        "curb": asdict(CURB),
        "curb_world_vertices_m": curb_vertices(CURB).tolist(),
        "roof_local_points_ground_origin_m": (ROOF + [0., 0., CG]).tolist(),
        "results": results,
        "elapsed_s": perf_counter() - started,
    }, indent=2) + "\n")
