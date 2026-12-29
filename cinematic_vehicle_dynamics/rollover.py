"""Free-body six-axis dynamics after separation, trip, roof return mapping and drag."""

from dataclasses import dataclass
from math import atan2, cos, hypot, sin

import numpy as np

RATE = 1200
SHIFT = 0.85
HANDOFF = 1.475
MASS = 1550.0
CG = 0.56
GRAVITY = 9.81
INERTIA = np.array([670.0, 2150.0, 2390.0])
WHEEL_X = np.array([1.568, 1.568, -1.232, -1.232])
WHEEL_Y = np.array([0.86, -0.86, 0.86, -0.86])
STATIC_LOAD = MASS * GRAVITY * np.array([0.22, 0.22, 0.28, 0.28])
TIRE_K = 285000.0
TIRE_C = 3400.0
TIRE_RADIUS = 0.33
TIRES = np.column_stack((WHEEL_X, WHEEL_Y, -CG - STATIC_LOAD / TIRE_K))
TRIP_POINTS = np.column_stack((WHEEL_X, WHEEL_Y * (1 + 0.10 / 0.86), np.full(4, -0.43)))
SHELL = np.array(
    [(x, y, z - CG) for x in (-1.92, 1.96) for y in (-0.93, 0.93) for z in (0.28, 0.65)]
)
ROOF = np.array([(x, y, z - CG) for x, z in ((-1.10, 1.37), (0.53, 1.42)) for y in (-0.61, 0.61)])
GRAVITY_FORCE = np.array([0.0, 0.0, -MASS * GRAVITY])


@dataclass(frozen=True)
class Curb:
    x: float = 63.91308799983359
    y: float = -0.4953785852695046
    along: float = 0.981117198022133
    angle: float = 0.7926187471506534
    bevel: float = 0.615
    height: float = 0.37731352270115165
    stiffness: float = 1973653.8825630583
    damping: float = 11500.0
    side: int = -1
    depth: float = 0.46701759108334673


@dataclass(frozen=True)
class Case:
    curb: Curb | None
    roof_yield: float = 27500.0
    roof_mu: float = 0.20


def rotation(yaw, pitch, roll):
    """Body +X forward, +Y left, +Z up. Pitch positive nose-up."""
    cy, sy, cp, sp, cr, sr = cos(yaw), sin(yaw), cos(pitch), sin(pitch), cos(roll), sin(roll)
    return np.array(
        [
            [cy * cp, -cy * sp * sr - sy * cr, -cy * sp * cr + sy * sr],
            [sy * cp, -sy * sp * sr + cy * cr, -sy * sp * cr - cy * sr],
            [sp, cp * sr, cp * cr],
        ]
    )


def curb_geometry(curb):
    """Face normal aimed out of the solid and positive station toward +X."""
    tangent = np.array([cos(curb.angle), -curb.side * sin(curb.angle), 0.0])
    normal = np.array([-sin(curb.angle), -curb.side * cos(curb.angle), curb.bevel])
    normal /= np.linalg.norm(normal)
    origin = np.array([curb.x, curb.y, 0.0])
    return origin, normal, tangent


def curb_contact(points, speeds, curb, origin, normal, tangent):
    # Finite prism. The closest supporting face supplies the contact normal.
    horizontal = np.array([normal[0], normal[1], 0.0])
    horizontal /= np.linalg.norm(horizontal)
    up = np.array([0.0, 0.0, 1.0])
    faces = np.array([normal, -horizontal, tangent, -tangent, up, -up])
    bounds = np.array([0.0, curb.depth, curb.along, curb.along, curb.height, 0.04])
    distances = (points - origin) @ faces.T - bounds
    nearest = distances.argmax(axis=1)
    gap = distances[np.arange(len(points)), nearest]
    directions = faces[nearest]
    approach = np.sum(speeds * directions, axis=1)
    load = (gap < 0.0) * np.maximum(0.0, -curb.stiffness * gap - curb.damping * approach)
    return load, directions, gap


def ground_contact(points, speeds, stiffness, damping):
    compression = np.maximum(0.0, -points[:, 2])
    load = (compression > 0.0) * np.maximum(0.0, stiffness * compression - damping * speeds[:, 2])
    return load, compression


def friction(speed, load, mu, transition=0.2):
    magnitude = np.linalg.norm(speed, axis=1)
    return -speed * (mu * load / np.maximum(magnitude, transition))[:, None]


def degrees_continuous(angles, value):
    return value + (2 * np.pi) * round((angles - value) / (2 * np.pi))


def curb_vertices(curb):
    origin, _, tangent = curb_geometry(curb)
    inward = np.array([tangent[1], -tangent[0], 0.0]) * -curb.side
    return np.array(
        [
            origin
            + station * tangent
            + (curb.depth if back else curb.bevel * height) * inward
            + [0.0, 0.0, height]
            for height in (0.0, curb.height)
            for station, back in (
                (-curb.along, False),
                (curb.along, False),
                (curb.along, True),
                (-curb.along, True),
            )
        ]
    )


def summarize(track, structure, ledger):
    def start_time(column):
        positive = structure[column > 0.0, 0]
        return float(positive[0]) if len(positive) else None

    travel = np.linalg.norm(np.diff(track[:, 1:3], axis=0), axis=1)
    return {
        **ledger,
        "first_car_load_s": start_time(structure[:, 6]),
        "first_curb_load_s": start_time(structure[:, 11]),
        "first_roof_load_s": start_time(structure[:, 9]),
        "maximum_absolute_euler_deg": dict(
            zip(("yaw", "pitch", "roll"), np.rad2deg(abs(track[:, [3, 12, 13]])).max(axis=0))
        ),
        "final_roll_deg": np.rad2deg(track[-1, 13]),
        "peak_roof_set_m": structure[:, 8].max(),
        "peak_roof_load_n": structure[:, 9].max(),
        "peak_curb_load_n": structure[:, 11].max(),
        "final_speed_m_s": np.linalg.norm(track[-1, 4:6]),
        "last_0_7_s_minimum_roof_load_n": structure[-841:, 9].min(),
        "last_0_7_s_travel_m": travel[-840:].sum(),
    }


def integrate(source, case, substeps=1, handoff=HANDOFF, roof_damping=15000.0, tread_scale=0., patch=False, yield_n=0., mounts=None, series=False, block=None, block_mass=0., mount_speed=0., coupled=False):
    result = source["a"].copy()
    count = len(result)
    structure = np.column_stack((source["structure"], np.zeros((count, 12))))

    case_curb = case.curb
    start = round((handoff) * RATE)
    before, row, after = result[start - 1 : start + 2]
    pos = np.array([row[1], row[2], CG + row[14]])
    orientation = rotation(row[3], row[12], row[13])
    c, s = cos(row[3]), sin(row[3])
    velocity = np.array(
        [c * row[4] - s * row[5], s * row[4] + c * row[5], (after[14] - before[14]) * RATE / 2]
    )
    omega_local = np.array(
        [(after[13] - before[13]) * RATE / 2, -(after[12] - before[12]) * RATE / 2, row[6]]
    )
    momentum = orientation @ (INERTIA * omega_local)
    yaw, roll = row[[3, 13]]
    steer = row[7]
    phases = row[8:12].copy()
    wheel_rate = (after[8:12] - before[8:12]) * RATE / 2
    if case_curb is not None:
        origin, normal, tangent = curb_geometry(case_curb)
    displacement = np.zeros(3)
    block_v = np.zeros(3)
    surface = None
    if tread_scale:
        from .tread import Envelope
        surface = Envelope(case_curb, curb_geometry(case_curb) if case_curb else None, tread_scale, patch=patch, yield_n=yield_n, series=series)
    roof_set = np.zeros(len(ROOF))
    dt = 1 / (RATE * substeps)
    if coupled:
        from .upright import Upright
        surface = Upright(case_curb, curb_geometry(case_curb) if case_curb else None,
                          tread_scale, patch=True, dt=dt, limit=mount_speed)
    if surface:
        surface.max_step = dt*mount_speed
    ledger = np.zeros(3)
    first_trip_point = None
    first_roof_point = None
    minimum_shell_height = 0.0
    minimum_roof_height = 0.0

    for step in range((count - 1 - start) * substeps + 1):
        omega = orientation @ ((orientation.T @ momentum) / INERTIA)
        roof_points = ROOF.copy()
        # Plastic return mapping uses the current stress-free roof geometry.
        roof_points[:, 2] -= roof_set
        arms = np.vstack((TIRES, SHELL, roof_points, TRIP_POINTS)) @ orientation.T
        if surface:
            arms[:4], arms[16:] = surface.supports(pos-displacement, orientation)
        points = arms + pos
        speeds = velocity + np.cross(omega, arms)

        tire_load, _ = ground_contact(points[:4], speeds[:4], TIRE_K, TIRE_C)
        forward = orientation[:2, 0] / max(np.linalg.norm(orientation[:2, 0]), 0.01)
        lateral = np.array([-forward[1], forward[0]])
        forward_speed = speeds[:4, :2] @ forward
        side_speed = speeds[:4, :2] @ lateral
        # Free rolling in the forward direction while tread faces the road.
        upright = np.clip(orientation[2, 2], 0.0, 1.0)
        rolling = 0.018 + 0.55 * (1 - upright)
        tire_friction = -np.outer(np.clip(forward_speed, -1.0, 1.0) * tire_load * rolling, forward)
        tire_friction += np.outer(
            -np.clip(side_speed * 3300.0, -0.88 * tire_load, 0.88 * tire_load), lateral
        )
        tire_force = np.column_stack((tire_friction, tire_load))

        shell_load, _ = ground_contact(points[4:12], speeds[4:12], 670000.0, 9500.0)
        shell_force = np.column_stack((friction(speeds[4:12, :2], shell_load, 0.31), shell_load))

        roof_section = slice(12, 16)
        roof_stiffness = 480000.0
        trial = roof_stiffness * np.maximum(0.0, -points[roof_section, 2])
        # Axial roof intrusion reduces ground penetration by the projected local-up travel.
        projection = max(0.0, -orientation[2, 2])
        plastic = np.maximum(
            0.0,
            (trial - case.roof_yield - 170000.0 * roof_set)
            / (roof_stiffness * projection + 170000.0),
        )
        plastic *= projection > 0.25
        plastic = np.minimum(plastic, 0.27 - roof_set)
        roof_set += plastic
        corrected = points[roof_section, 2] + projection * plastic
        roof_load = (corrected < 0.0) * np.maximum(
            0.0, -roof_stiffness * corrected - roof_damping * speeds[roof_section, 2]
        )
        roof_force = np.column_stack(
            (friction(speeds[roof_section, :2], roof_load, case.roof_mu), roof_load)
        )

        trip_points = points[16:]
        if surface and case_curb is not None:
            trip_load, directions, distance = surface.reaction(trip_points-displacement, speeds[16:]-block_v)
        elif case_curb is not None:
            trip_load, directions, distance = curb_contact(
                trip_points, speeds[16:], case_curb, origin, normal, tangent
            )
        else:
            trip_load, directions = np.zeros(4), np.zeros((4, 3))
        trip_force = trip_load[:, None] * directions

        if mount_speed and not coupled:
            # Include only transverse arm correction: along-normal compression
            # has identically zero moment about the contact normal.
            arms[16:] += surface.offset @ orientation.T
        forces = np.vstack((tire_force, shell_force, roof_force, trip_force))
        torques = np.cross(arms, forces)
        roof_slip = (
            np.linalg.norm(speeds[roof_section, :2], axis=1) @ roof_load / max(roof_load.sum(), 1.0)
        )
        minimum_shell_height = min(minimum_shell_height, float(points[4:12, 2].min()))
        minimum_roof_height = min(minimum_roof_height, float(corrected.min()))
        if first_trip_point is None and trip_load.any():
            k = int(trip_load.argmax())
            first_trip_point = (trip_points[k] - distance[k] * directions[k]).tolist()
        if first_roof_point is None and roof_load.any():
            first_roof_point = points[12 + int(roof_load.argmax())].tolist()

        if step % substeps == 0:
            i = start + step // substeps
            if block is not None:
                block[i] = displacement
            if surface and mounts is not None:
                mounts[i] = surface.offset if series else surface.set
            yaw = degrees_continuous(yaw, atan2(orientation[1, 0], orientation[0, 0]))
            roll = degrees_continuous(roll, atan2(orientation[2, 1], orientation[2, 2]))
            pitch = atan2(orientation[2, 0], hypot(orientation[0, 0], orientation[1, 0]))
            c, s = cos(yaw), sin(yaw)
            result[i, 1:] = (
                *pos[:2],
                yaw,
                c * velocity[0] + s * velocity[1],
                -s * velocity[0] + c * velocity[1],
                (orientation[:, 2] @ omega) * cos(roll) / max(cos(pitch), 0.01)
                + (orientation[:, 1] @ omega) * sin(roll) / max(cos(pitch), 0.01),
                steer,
                *phases,
                pitch,
                roll,
                pos[2] - CG,
                *tire_load,
            )
            structure[i, 8:12] = roof_set.max(), roof_load.sum(), roof_slip, trip_load.sum()
            structure[i, 12:16] = roof_set
            structure[i, 16:20] = roof_load
        if step == (count - 1 - start) * substeps:
            break
        ledger += dt * np.array(
            [trip_load.sum(), roof_load.sum(), (torques[16:].sum(axis=0) @ orientation[:, 0])]
        )
        # Semi-implicit translational and angular-momentum integration.
        drag = -0.43 * np.linalg.norm(velocity[:2]) * np.r_[velocity[:2], 0.0]
        velocity += dt * (forces.sum(axis=0) + GRAVITY_FORCE + drag) / MASS
        pos += dt * velocity
        if block_mass:
            # Translation on the road only. Equal and opposite impulse before
            # projected Coulomb friction. Never let friction reverse the block.
            push = -trip_force.sum(0)
            block_v[:2] += push[:2] * dt/block_mass
            budget = .67 * max(0., GRAVITY - push[2]/block_mass) * dt
            block_v *= max(0., 1. - budget/max(np.linalg.norm(block_v), 1.e-12))
            displacement += dt * block_v
        momentum += dt * torques.sum(axis=0)
        omega = orientation @ ((orientation.T @ momentum) / INERTIA)
        wx, wy, wz = omega
        skew = np.array([[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]])
        angle = np.linalg.norm(omega) * dt
        a = dt * np.sinc(angle / np.pi)
        b = 0.5 * dt**2 * np.sinc(angle / (2 * np.pi)) ** 2
        orientation = (np.eye(3) + a * skew + b * (skew @ skew)) @ orientation
        # Only contacting tread approaches its rolling angular speed.
        wheel_rate += dt * (tire_load > 0.0) * (forward_speed / TIRE_RADIUS - wheel_rate) * 24.0
        phases += dt * wheel_rate
        steer *= np.exp(-2.5 * dt)

    return (
        result,
        structure,
        {
            "curb_impulse_ns": ledger[0],
            "roof_impulse_ns": ledger[1],
            "curb_roll_angular_impulse_nms": ledger[2],
            "first_trip_point_world_m": first_trip_point,
            "first_roof_point_world_m": first_roof_point,
            "minimum_shell_z_m": minimum_shell_height,
            "minimum_corrected_roof_z_m": minimum_roof_height,
        },
    )


COMPONENTS = np.array(
    [
        [[-2.24, 2.53], [-0.70, 0.70], [0.24, 0.68]],  # bumpers, front apron and rear apron
        [[-1.78, 1.97], [-0.94, 0.94], [0.34, 0.92]],  # fenders, doors and engine body
        [[-1.30, 0.80], [-0.73, 0.73], [0.85, 1.42]],  # cabin and roof
        [[1.24, 1.90], [0.72, 0.98], [0.0, 0.66]],  # front left tire
        [[1.24, 1.90], [-0.98, -0.72], [0.0, 0.66]],  # front right tire
        [[-1.56, -0.90], [0.72, 0.98], [0.0, 0.66]],  # rear left tire
        [[-1.56, -0.90], [-0.98, -0.72], [0.0, 0.66]],  # rear right tire
    ]
)


def frames(rows):
    return np.array([rotation(yaw, pitch, roll) for yaw, pitch, roll in rows[:, [3, 12, 13]]])


def projection_clearance(a, b):
    """Separate all pairs of projected component boxes using 2D SAT axes."""
    a_basis, b_basis = frames(a), frames(b)
    candidates = np.concatenate(
        (a_basis[:, :2].transpose(0, 2, 1), b_basis[:, :2].transpose(0, 2, 1)), axis=1
    )
    candidates = candidates[:, :, [1, 0]] * [-1.0, 1.0]
    lengths = np.linalg.norm(candidates, axis=2)
    directions = candidates / np.maximum(lengths[:, :, None], 1e-6)
    centers = COMPONENTS.mean(axis=2) - [0.0, 0.0, CG]
    radii = np.diff(COMPONENTS, axis=2)[:, :, 0] / 2
    a_axes = directions @ a_basis[:, :2]
    b_axes = directions @ b_basis[:, :2]
    delta = np.sum(directions * (a[:, None, 1:3] - b[:, None, 1:3]), axis=2)
    delta = (
        delta[:, :, None, None]
        + (a_axes @ centers.T)[:, :, :, None]
        - (b_axes @ centers.T)[:, :, None, :]
    )
    span = (abs(a_axes) @ radii.T)[:, :, :, None] + (abs(b_axes) @ radii.T)[:, :, None, :]
    margin = abs(delta) - span
    margin[lengths < 1e-6] = -np.inf
    separating = margin.max(axis=1)
    return separating.min(axis=(1, 2))
