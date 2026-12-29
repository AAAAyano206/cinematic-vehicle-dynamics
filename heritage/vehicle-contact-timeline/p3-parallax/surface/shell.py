"""Metric contact shell for the stage3 projection renderer.

Local coordinates are (+visible side, up from ground, forward), in metres.
The origin is between the axles at ground height. No renderer import is needed.
"""

from pathlib import Path

import numpy as np
import torch


HALF_WIDTH = 0.93
HALF_LENGTH = 2.30
CORNER = 0.22
FLOOR = 0.17
AXLES = (-1.40, 1.40)
ARCH_WIDTH = 0.405
ARCH_HEIGHT = 0.555
# Constraints a*x + b*y + c*z <= h. The upper planes define one roof envelope.
PLANES = (
    (0, -1, 0, -FLOOR),
    (0, 1, 0, 1.48),
    (0, 1, 0.55, 0.76 + 0.55 * HALF_LENGTH),
    (0, 1, -0.63, 0.82 + 0.63 * HALF_LENGTH),
    (2.35, 1, 0, 0.90 + 2.35 * HALF_WIDTH),
    (-2.35, 1, 0, 0.90 + 2.35 * HALF_WIDTH),
)


def _slab(origin, direction, extent):
    parallel = direction.abs() < 1e-10
    inverse = torch.where(parallel, 1, direction).reciprocal()
    p, q = (-extent - origin) * inverse, (extent - origin) * inverse
    valid = abs(origin) <= extent
    near = torch.where(parallel, -torch.inf if valid else torch.inf, p.minimum(q))
    far = torch.where(parallel, torch.inf if valid else -torch.inf, p.maximum(q))
    return near, far


def _ellipse(ox, oy, dx, dy):
    """Interval inside a unit circle in scaled two-dimensional coordinates."""
    a = dx.square() + dy.square()
    b = ox * dx + oy * dy
    c = ox * ox + oy * oy - 1
    disc = b.square() - a * c
    moving = a > 1e-20
    mid = -b / a.clamp_min(1e-20)
    span = disc.clamp_min(0).sqrt() / a.clamp_min(1e-20)
    near = torch.where(moving & (disc >= 0), mid - span, torch.inf)
    far = torch.where(moving & (disc >= 0), mid + span, -torch.inf)
    if c <= 0:
        near = torch.where(moving, near, -torch.inf)
        far = torch.where(moving, far, torch.inf)
    return near, far


def _prism(eye, direction):
    ox, _, oz = eye
    dx, _, dz = direction
    x_outer = _slab(ox, dx, HALF_WIDTH)
    z_outer = _slab(oz, dz, HALF_LENGTH)
    x_inner = _slab(ox, dx, HALF_WIDTH - CORNER)
    z_inner = _slab(oz, dz, HALF_LENGTH - CORNER)
    near = torch.full_like(dx, torch.inf)
    far = torch.full_like(dx, -torch.inf)

    def include(lo, hi):
        nonlocal near, far
        valid = lo <= hi
        near = near.minimum(torch.where(valid, lo, torch.inf))
        far = far.maximum(torch.where(valid, hi, -torch.inf))

    for x, z in ((x_outer, z_inner), (x_inner, z_outer)):
        include(x[0].maximum(z[0]), x[1].minimum(z[1]))
    # A union of two strips and four disks is the exact rounded rectangle.
    for sx in (-1, 1):
        for sz in (-1, 1):
            include(*_ellipse(
                (ox - sx * (HALF_WIDTH - CORNER)) / CORNER,
                (oz - sz * (HALF_LENGTH - CORNER)) / CORNER,
                dx / CORNER, dz / CORNER,
            ))
    return near, far


def _bounds(eye, direction):
    ox, oy, oz = eye
    dx, dy, dz = direction
    near, far = _prism(eye, direction)
    for a, b, c, h in PLANES:
        distance = h - (a * ox + b * oy + c * oz)
        slope = a * dx + b * dy + c * dz
        parallel = slope.abs() < 1e-10
        depth = distance / torch.where(parallel, 1, slope)
        near = near.maximum(torch.where(slope < -1e-10, depth, -torch.inf))
        far = far.minimum(torch.where(slope > 1e-10, depth, torch.inf))
        if distance < 0:
            near = near.masked_fill(parallel, torch.inf)
    return near, far


def depth(eye, direction):
    """First nonnegative contact depth for a shared origin and broadcast rays.

    Directions use the renderer's unnormalized inverse-projection basis.
    Misses return positive infinity. Input tensors stay on their original device.
    """
    _, oy, oz = eye
    _, dy, dz = direction
    near, far = _bounds(eye, direction)
    first = near.clamp_min(0)
    exit_depth = far
    for axle in AXLES:
        opening, closing = _ellipse(
            (oz - axle) / ARCH_WIDTH, (oy - FLOOR) / ARCH_HEIGHT,
            dz / ARCH_WIDTH, dy / ARCH_HEIGHT,
        )
        in_opening = (opening <= first) & (first < closing)
        first = torch.where(in_opening, closing, first)
        exit_depth = exit_depth.minimum(torch.where(opening > 0, opening, torch.inf))
    hit = torch.where((near < 0) & (first == 0), exit_depth, first)
    return torch.where((near <= far) & (hit >= 0) & (hit <= far), hit, torch.inf)


def _roof(x, z):
    return np.minimum.reduce([h - a * x - c * z for a, b, c, h in PLANES if b == 1])


def _bottom(z):
    radius = np.minimum(*(np.abs(z - axle) / ARCH_WIDTH for axle in AXLES))
    return FLOOR + ARCH_HEIGHT * np.sqrt(np.maximum(0.0, 1 - radius**2))


def _half_span(z):
    corner_z = np.maximum(0, np.abs(z) - (HALF_LENGTH - CORNER))
    return HALF_WIDTH - CORNER + np.sqrt(np.maximum(0, CORNER**2 - corner_z**2))


def inside(points, tolerance=1e-9):
    """Test occupancy of the shell solid, including its true arch cutouts."""
    x, y, z = np.moveaxis(np.asarray(points, dtype=float), -1, 0)
    return (
        (np.abs(z) <= HALF_LENGTH + tolerance)
        & (np.abs(x) <= _half_span(z) + tolerance)
        & (y >= _bottom(z) - tolerance)
        & (y <= _roof(x, z) + tolerance)
    )


def surface_normal(point):
    """Return the outward unit normal at a contact point in local coordinates."""
    x, y, z = np.asarray(point, dtype=float)
    corner_x = max(0, abs(x) - (HALF_WIDTH - CORNER))
    corner_z = max(0, abs(z) - (HALF_LENGTH - CORNER))
    radius = np.hypot(corner_x, corner_z)
    surfaces = []
    if radius > 0:
        surfaces.append((radius - CORNER, (np.sign(x) * corner_x / radius, 0,
                                           np.sign(z) * corner_z / radius)))
    for a, b, c, h in PLANES:
        normal = np.array((a, b, c), dtype=float)
        length = np.linalg.norm(normal)
        surfaces.append(((a * x + b * y + c * z - h) / length, normal / length))
    for axle in AXLES:
        v = (y - FLOOR) / ARCH_HEIGHT
        u = (z - axle) / ARCH_WIDTH
        length = np.hypot(v / ARCH_HEIGHT, u / ARCH_WIDTH)
        if length > 0:
            surfaces.append(((1 - np.hypot(u, v)) * ARCH_WIDTH,
                             (0, -v / ARCH_HEIGHT / length, -u / ARCH_WIDTH / length)))
    return np.asarray(min(surfaces, key=lambda item: abs(item[0]))[1])


def raycast(origin, direction):
    """Scalar contact query. Return (distance in metres, point, normal), or None."""
    eye = np.asarray(origin, dtype=float)
    vector = np.asarray(direction, dtype=float)
    length = np.linalg.norm(vector)
    if eye.shape != (3,) or vector.shape != (3,) or not np.isfinite(eye).all() or not np.isfinite(length) or length == 0:
        raise ValueError("Expected finite three-dimensional origin and nonzero direction")
    vector = vector / length
    hit = depth(eye, tuple(torch.as_tensor(vector))).item()
    if not np.isfinite(hit):
        return None
    point = eye + hit * vector
    return hit, point, surface_normal(point)


def mesh(longitudinal=200, lateral=24):
    """Return indexed (vertices, triangles) for the same shell, tessellated."""
    if longitudinal < 2 or lateral < 2:
        raise ValueError("Mesh resolution must be at least two in each direction")
    arch_samples = ARCH_WIDTH * np.sin(np.linspace(-np.pi / 2, np.pi / 2, 81))
    z = np.unique(np.concatenate([
        np.linspace(-HALF_LENGTH, HALF_LENGTH, longitudinal + 1),
        np.array([-HALF_LENGTH + CORNER, HALF_LENGTH - CORNER]),
        *(axle + arch_samples for axle in AXLES),
    ]))
    x = _half_span(z)[:, None] * np.linspace(-1, 1, lateral + 1)
    z = np.broadcast_to(z[:, None], x.shape)
    top = np.stack((x, _roof(x, z), z), axis=-1)
    bottom = np.stack((x, _bottom(z), z), axis=-1)
    vertices = np.concatenate((top.reshape(-1, 3), bottom.reshape(-1, 3)))
    rows, cols = x.shape
    upper = np.arange(rows * cols).reshape(rows, cols)
    lower = upper + rows * cols

    def triangles(a, b, c, d):
        return np.stack((np.stack((a, b, c), -1), np.stack((a, c, d), -1)), -2).reshape(-1, 3)

    faces = [triangles(upper[:-1, :-1], upper[1:, :-1], upper[1:, 1:], upper[:-1, 1:]),
             triangles(lower[:-1, :-1], lower[:-1, 1:], lower[1:, 1:], lower[1:, :-1])]
    boundary = np.r_[upper[0, ::-1], upper[1:, 0], upper[-1, 1:], upper[-2:0:-1, -1]]
    successor = np.roll(boundary, -1)
    faces.append(triangles(successor, boundary, boundary + rows * cols, successor + rows * cols))
    return vertices, np.concatenate(faces)


def export_obj(path):
    """Write the tessellated shell as an outward-oriented Wavefront OBJ."""
    vertices, faces = mesh()
    with Path(path).open("w") as handle:
        handle.write("# Stage 3 body shell, local metres\n")
        np.savetxt(handle, vertices, fmt="v %.8f %.8f %.8f")
        np.savetxt(handle, faces + 1, fmt="f %d %d %d")


def project_uv(eye, direction, source_projection):
    """Project the visible surface point to the view's original photo pixels."""
    times = depth(eye, direction)
    valid = times.isfinite()
    times = torch.where(valid, times, 0)
    x, y, z = [o + times * d for o, d in zip(eye, direction)]
    u, v, w = [a * x + b * y + c * z + e for a, b, c, e in source_projection]
    valid = valid & (w > 0)
    w = torch.where(valid, w, 1)
    return torch.where(valid, u / w, -2048), torch.where(valid, v / w, -2048)


def install(m):
    """Install the geometry-backed chart into stage3 render.py (02, 03, 04)."""
    if m.view not in (2, 3, 4):
        raise ValueError(f"Unsupported source view: {m.view}")
    source_projection = np.asarray(m.P0, dtype=float).tolist()
    previous = m.chart

    def chart(projected_pose):
        eye, direction = m.rays(projected_pose)
        return project_uv(eye, direction, source_projection)

    m.chart = chart
    return previous
