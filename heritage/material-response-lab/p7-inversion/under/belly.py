"""Procedural P6-compatible underside pass for the P7 rollover renderer."""

from functools import lru_cache
from itertools import product
import math

import cv2 as cv
import numpy as np


HEIGHT, WIDTH = 720, 1280
AXLES = (1.4, -1.4)
HUB_Y = 0.34162
TIRE_RADIUS = 0.335
OUTER_X = 0.8655
INNER_X = OUTER_X - TIRE_RADIUS * 0.456
NEAR = 0.055
SILL_Y = 0.285
LIGHT = np.array([-0.40, -0.73, 0.55])
RUBBER_PROFILE = (
    (INNER_X, 0.294), (INNER_X + 0.011, 0.322), (INNER_X + 0.030, TIRE_RADIUS),
    (OUTER_X - 0.030, TIRE_RADIUS), (OUTER_X - 0.011, 0.322), (OUTER_X, 0.294),
)


class _Mesh:
    def __init__(self):
        self.faces = []

    def face(self, points, bgr, toward):
        points = np.asarray(points, np.float64)
        normal = np.cross(points[1] - points[0], points[2] - points[0])
        normal /= np.linalg.norm(normal)
        if normal @ toward < 0:
            normal = -normal
        if bgr is not None:
            light = 0.66 + 0.30 * max(0.0, normal @ LIGHT) + 0.08 * abs(normal[0])
            bgr = np.rint(np.asarray(bgr) * light).astype(np.uint8)
        self.faces.append((points, normal, bgr))

    def plate(self, footprint, height, lip, bgr):
        """A chamfered pressing with a turned-up return."""
        footprint = np.asarray(footprint)
        center = footprint.mean(axis=0)
        inset = center + (footprint - center) * [0.91, 0.96]

        def ring(outline, y):
            return np.column_stack([outline[:, 0], np.full(len(outline), y), outline[:, 1]])

        lower, upper = ring(inset, height), ring(footprint, height + lip)
        self.face(lower, bgr, (0, -1, 0))
        for i in range(len(lower)):
            j = (i + 1) % len(lower)
            outward = (upper[i] + upper[j]) * 0.5 - [center[0], height, center[1]]
            self.face([lower[i], lower[j], upper[j], upper[i]], bgr, outward)

    def tube(self, start, end, r0, r1, bgr, sides=8):
        """A truncated round section with shaded ends."""
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        axis = end - start
        axis /= np.linalg.norm(axis)
        ref = [1, 0, 0] if abs(axis[0]) < 0.8 else [0, 0, 1]
        across = np.cross(axis, ref)
        across /= np.linalg.norm(across)
        last = np.cross(axis, across)
        angles = np.arange(sides) * (math.tau / sides)
        ring = np.cos(angles)[:, None] * across + np.sin(angles)[:, None] * last
        a, b = start + r0 * ring, end + r1 * ring
        for i in range(sides):
            j = (i + 1) % sides
            self.face([a[i], a[j], b[j], b[i]], bgr, ring[i] + ring[j])
        self.face(a, bgr, -axis)
        self.face(b, bgr, axis)


@lru_cache(maxsize=1)
def _chassis():
    mesh = _Mesh()
    # Opaque sill and bumper proxy faces write depth, preserving the side pass.
    for sign in (-1, 1):
        def flank(z0, z1, y0, y1, x0=0.879, x1=0.879):
            mesh.face([(sign*x0, y0, z0), (sign*x1, y1, z1),
                       (sign*x1, 0.88, z1), (sign*x0, 0.88, z0)], None, (sign, 0, 0))

        flank(-2.25, -1.72, 0.34, SILL_Y, 0.69, 0.879)
        flank(-1.08, 1.08, SILL_Y, SILL_Y)
        flank(1.72, 2.23, SILL_Y, 0.33, 0.879, 0.67)
        for axle in AXLES:
            stations = np.linspace(-0.32, 0.32, 13)
            arch = HUB_Y + np.sqrt(0.348**2 - stations**2)
            arch[[0, -1]] = SILL_Y
            zs = axle + stations
            for z0, z1, y0, y1 in zip(zs[:-1], zs[1:], arch[:-1], arch[1:]):
                flank(z0, z1, y0, y1)
    for end, width, height in ((2.23, 0.67, 0.33), (-2.25, 0.69, 0.34)):
        mesh.face([(-width, height, end), (width, height, end),
                   (width, 0.74, end), (-width, 0.74, end)], None, (0, 0, np.sign(end)))

    pan = [
        (-2.19, 0.54, 0.35), (-1.92, 0.67, 0.31), (-1.71, 0.64, 0.30),
        (-1.62, 0.60, 0.33), (-1.17, 0.60, 0.33), (-1.04, 0.81, 0.282),
        (1.04, 0.81, 0.282), (1.17, 0.60, 0.33), (1.65, 0.60, 0.33),
        (1.76, 0.62, 0.305), (1.95, 0.65, 0.30), (2.19, 0.52, 0.34),
    ]
    for (z0, w0, y0), (z1, w1, y1) in zip(pan[:-1], pan[1:]):
        mesh.face([(-w0, y0, z0), (w0, y0, z0), (w1, y1, z1), (-w1, y1, z1)],
                  (37, 38, 38), (0, -1, 0))

    for sign in (-1, 1):
        cover = [(0.45, -1.10), (0.76, -1.01), (0.79, -0.89), (0.78, 0.85),
                 (0.71, 1.02), (0.43, 1.10), (0.36, 0.75), (0.36, -0.83)]
        mesh.plate([(sign*x, z) for x, z in cover], 0.245, 0.038, (53, 54, 53))
        mesh.tube((sign*0.755, 0.271, -1.04), (sign*0.755, 0.271, 1.05),
                  0.023, 0.023, (55, 55, 51), sides=6)
        for z in (-0.78, -0.38, 0.08, 0.53, 0.85):
            mesh.tube((sign*0.44, 0.242, z+0.045), (sign*0.69, 0.242, z-0.045),
                      0.009, 0.009, (67, 67, 64), sides=5)
            mesh.tube((sign*0.702, 0.251, z), (sign*0.702, 0.234, z),
                      0.015, 0.013, (108, 105, 98), sides=6)

    # Engine guard, finned sump, rear heat shield and nested subframes.
    mesh.plate([(-0.55, 1.66), (-0.48, 0.91), (-0.31, 0.68), (0.28, 0.69),
                (0.50, 0.89), (0.55, 1.59), (0.43, 1.90), (-0.42, 1.88)],
               0.234, 0.077, (64, 66, 64))
    mesh.plate([(-0.23, 0.94), (-0.13, 0.78), (0.16, 0.78), (0.30, 0.99),
                (0.28, 1.43), (0.12, 1.53), (-0.20, 1.47)],
               0.168, 0.074, (101, 101, 96))
    for x in np.linspace(-0.15, 0.20, 6):
        mesh.tube((x, 0.165, 0.93), (x+0.023, 0.165, 1.39),
                  0.010, 0.012, (122, 122, 116), sides=6)
    mesh.plate([(-0.39, -1.95), (-0.49, -1.48), (-0.41, -0.73), (-0.29, -0.45),
                (0.38, -0.52), (0.48, -0.91), (0.47, -1.62), (0.30, -1.98)],
               0.258, 0.070, (91, 94, 96))
    mesh.plate([(-0.28, -1.45), (-0.33, -0.93), (-0.19, -0.69),
                (0.26, -0.71), (0.37, -0.96), (0.29, -1.52)],
               0.209, 0.060, (55, 57, 57))

    for axle in AXLES:
        for offset in (-0.25, 0.26):
            mesh.tube((-0.62, 0.24, axle + offset), (0.62, 0.24, axle + offset),
                      0.026, 0.026, (65, 65, 62))
        for sign in (-1, 1):
            hub = (sign * (INNER_X + 0.01), HUB_Y, axle)
            joint = (sign * 0.64, 0.22, axle)
            for offset in (-0.28, 0.24):
                mesh.tube((sign * 0.39, 0.25, axle+offset), joint,
                          0.030, 0.033, (83, 81, 74))
            mesh.tube((sign * 0.21, 0.32, axle), hub, 0.021, 0.023, (99, 98, 92))
            mesh.tube(joint, hub, 0.046, 0.037, (64, 65, 64))
            for x in (0.55, 0.578, 0.605):
                mesh.tube((sign*x, 0.334, axle),
                          (sign*(x+0.016), 0.335, axle), 0.040, 0.032, (41, 42, 43))
            mesh.tube((sign * 0.52, 0.24, axle-0.21), (sign*0.60, 0.21, axle-0.12),
                      0.038, 0.019, (112, 108, 98))

    # Heat-stained downpipe, flex joint, resonator and rear silencer.
    pipe = [(-0.35, 0.245, 1.51), (-0.36, 0.184, 1.13), (-0.32, 0.163, 0.79),
            (-0.24, 0.159, 0.55), (-0.16, 0.157, 0.30), (-0.15, 0.16, -0.44),
            (-0.22, 0.186, -0.92), (-0.34, 0.201, -1.37),
            (-0.35, 0.196, -1.78), (-0.45, 0.229, -2.09)]
    for i, (start, end) in enumerate(zip(pipe[:-1], pipe[1:])):
        tint = (85, 94, 103) if i < 4 else (97, 100, 102)
        mesh.tube(start, end, 0.027, 0.027, tint)
    for z in np.linspace(0.46, 0.63, 9):
        x = np.interp(z, [0.30, 0.55, 0.79], [-0.16, -0.24, -0.32])
        mesh.tube((x, 0.166, z), (x-0.004, 0.166, z+0.014),
                  0.034, 0.033, (107, 113, 118), sides=7)
    mesh.tube((-0.158, 0.168, 0.21), (-0.152, 0.168, -0.37),
              0.052, 0.055, (128, 128, 126), sides=10)
    mesh.tube((-0.34, 0.228, -1.32), (-0.35, 0.22, -1.80),
              0.102, 0.099, (111, 112, 113), sides=12)
    mesh.tube((-0.43, 0.228, -2.02), (-0.47, 0.23, -2.14),
              0.036, 0.033, (98, 100, 102))
    mesh.tube((-0.466, 0.23, -2.137), (-0.471, 0.23, -2.144),
              0.024, 0.024, (19, 20, 20))
    return mesh.faces


def _clip(points):
    """Clip a convex polygon against the homogeneous near plane."""
    out = []
    prev = points[-1]
    for point in points:
        if (prev[2] >= NEAR) != (point[2] >= NEAR):
            out.append(prev + (point - prev) * ((NEAR - prev[2]) / (point[2] - prev[2])))
        if point[2] >= NEAR:
            out.append(point)
        prev = point
    return np.asarray(out)


def _rect(xy, bounds):
    lo = np.maximum(np.floor(xy.min(axis=0)) - 1, bounds[:2])
    hi = np.minimum(np.ceil(xy.max(axis=0)) + 2, bounds[2:])
    return (*lo.astype(int), *hi.astype(int)) if np.all(lo < hi) else None


def _box(P, lower, upper, bounds):
    box = np.asarray(list(product(*zip(lower, upper)))) @ P[:, :3].T + P[:, 3]
    if np.all(box[:, 2] < NEAR):
        return None
    if np.any(box[:, 2] < NEAR):
        clipped = list(box[box[:, 2] >= NEAR])
        for i in range(8):
            for bit in (1, 2, 4):
                j = i ^ bit
                if j <= i or (box[i, 2] >= NEAR) == (box[j, 2] >= NEAR):
                    continue
                a, b = box[i], box[j]
                clipped.append(a + (b-a)*((NEAR-a[2])/(b[2]-a[2])))
        box = np.asarray(clipped)
    return _rect(box[:, :2] / box[:, 2:], bounds)


class _Raster:
    def __init__(self, P, inverse, camera, bounds):
        self.P, self.inverse, self.camera, self.bounds = P, inverse, camera, bounds
        x0, y0, x1, y1 = bounds
        self.depth = np.zeros((y1-y0, x1-x0), np.float32)
        self.color = np.zeros((*self.depth.shape, 3), np.uint8)
        self.paint = np.zeros(self.depth.shape, bool)
        self.x = np.arange(x0, x1, dtype=np.float32)[None, :]
        self.y = np.arange(y0, y1, dtype=np.float32)[:, None]

    def slices(self, bounds):
        x, y = self.bounds[:2]
        u0, v0, u1, v1 = bounds
        return slice(v0-y, v1-y), slice(u0-x, u1-x)

    def face(self, points, normal, bgr):
        facing = (self.camera - points[0]) @ normal
        if facing <= 1e-7:
            return
        proj = points @ self.P[:, :3].T + self.P[:, 3]
        if np.any(proj[:, 2] < NEAR):
            proj = _clip(proj)
            if len(proj) < 3:
                return
        xy = proj[:, :2] / proj[:, 2:]
        sub = _rect(xy, self.bounds)
        if sub is None:
            return
        y, x = self.slices(sub)
        depth = self.depth[y, x]
        coords = np.rint((xy - sub[:2]) * 256).astype(np.int32)
        coverage = cv.fillConvexPoly(np.zeros(depth.shape, np.uint8), coords, 1, shift=8)
        # Reciprocal camera depth is affine on a projected plane.
        a, b, c = normal @ self.inverse / -facing
        inv_z = a*self.x[:, x] + b*self.y[y, :] + c
        mask = (coverage != 0) & (inv_z > depth + 1e-7) & (inv_z <= 1/NEAR + 1e-6)
        depth[mask] = inv_z[mask]
        self.paint[y, x][mask] = bgr is not None
        if bgr is not None:
            self.color[y, x][mask] = bgr

    def rays(self, y, x):
        return [a*self.x[:, x] + b*self.y[y, :] + c for a, b, c in self.inverse]


def _cone_hit(dx, dy, dz, cx, cy, cz, left, right, r0, r1, closest, slopes):
    """Accumulate camera-ray crossings of a finite conical tire shoulder."""
    slope = (r1 - r0) / (right - left)
    radius_at_camera = r0 + (cx - left) * slope
    a = dy*dy + dz*dz - (slope*dx)**2
    b = cy*dy + cz*dz - radius_at_camera*slope*dx
    c = cy*cy + cz*cz - radius_at_camera**2
    disc = b*b - a*c
    root = np.sqrt(np.maximum(0, disc))
    # Stable quadratic. The second root is the linear limit when a = 0.
    q = -b - np.copysign(root, b)
    for t in (q / np.where(abs(a) > 1e-15, a, np.nan),
              c / np.where(abs(q) > 1e-15, q, np.nan)):
        at_x = cx + t*dx
        use = (disc >= 0) & (left <= at_x) & (at_x <= right) & (t >= NEAR) & (t < closest)
        closest[use] = t[use]
        slopes[use] = slope


def _band(x, center, width):
    return np.exp(-((x-center)/width)**2)


def _tread(axial, ry, rz, slopes, spin):
    angle = np.arctan2(ry, rz)
    lateral = 2 * (axial-INNER_X)/(OUTER_X-INNER_X)-1
    radius = np.hypot(ry, rz)
    light = np.clip((-0.74*ry + 0.45*rz)/radius - 0.19*slopes, 0, 1)
    grooves = _band(lateral, -0.45, 0.055) + _band(lateral, 0.09, 0.053)
    grooves += _band(lateral, 0.53, 0.060)
    blocks = np.sin(23*(angle + spin) + 4.6*abs(lateral) + 0.9*np.sin(9*lateral))
    sipes = np.clip(1.0-abs(blocks)*4.0, 0, 1) * (0.44 + 0.56*abs(lateral))
    edges = _band(abs(lateral), 0.68, 0.077)
    value = 23 + 25*light - (9+4*light)*grooves - 12*sipes + 5*edges
    return np.column_stack([value*1.05, value, value*0.98])


def _inner_face(ry, rz, spin, side):
    angle = np.arctan2(ry, rz)
    radius = np.hypot(ry, rz)
    phase = angle + spin
    rubber = 23 + 4*side + 5*np.sin(angle+0.65)
    rubber += 8*_band(radius, 0.279, 0.004) + 6*_band(radius, 0.244, 0.005)
    rubber += 3.6*np.sin(47*phase)*_band(radius, 0.254, 0.006)
    col = np.column_stack([rubber*1.05, rubber, rubber])

    rim = 31 + 16*(0.5+0.5*np.cos(angle+1.5*side))
    rim += 52*_band(radius, 0.209, 0.004) + 26*_band(radius, 0.189, 0.005)
    rim += 11*_band(radius, 0.171, 0.004)
    use = radius < 0.216
    col[use] = np.column_stack([rim[use]*1.06, rim[use], rim[use]*0.96])
    disc = 72 + 16*np.cos(angle+0.42) + 8*np.sin(180*radius)**2
    vents = np.clip(1-abs(np.sin(17*phase + 42*radius))*4, 0, 1)
    disc -= 26*vents*_band(radius, 0.141, 0.006)
    use = radius < 0.153
    col[use] = np.column_stack([disc[use]*0.95, disc[use], disc[use]*1.03])

    # The caliper stays attached to the knuckle while the rotor spins.
    use = (0.118 < radius) & (radius < 0.163) & (np.cos(angle + side*0.95) > 0.93)
    col[use] = (54, 58, 66)
    hat = 57 + 13*np.cos(angle) + 29*_band(radius, 0.067, 0.005)
    lugs = _band(radius, 0.052, 0.008)*np.clip(1-abs(np.sin(2.5*phase))*3, 0, 1)
    hat += 49*lugs + 28*_band(radius, 0.026, 0.007)
    use = radius < 0.081
    col[use] = np.column_stack([hat[use]*1.06, hat[use], hat[use]*0.96])
    return col


def _wheel(raster, side, axle, spin):
    sub = _box(raster.P, (min(side*INNER_X, side*OUTER_X), HUB_Y-TIRE_RADIUS, axle-TIRE_RADIUS),
               (max(side*INNER_X, side*OUTER_X), HUB_Y+TIRE_RADIUS, axle+TIRE_RADIUS),
               raster.bounds)
    if sub is None:
        return
    y, x = raster.slices(sub)
    dx, dy, dz = raster.rays(y, x)
    dx *= side
    cx, cy, cz = raster.camera * [side, 1, 1] - [0, HUB_Y, axle]
    closest = np.full(dx.shape, np.inf, dtype=np.float32)
    slopes = np.zeros_like(closest)
    for (left, r0), (right, r1) in zip(RUBBER_PROFILE[:-1], RUBBER_PROFILE[1:]):
        _cone_hit(dx, dy, dz, cx, cy, cz, left, right, r0, r1, closest, slopes)

    caps = [(INNER_X, 1)] if cx < INNER_X else []
    if cx > OUTER_X:
        caps.append((OUTER_X, 2))
    label = np.zeros(dx.shape, np.uint8)
    for cap, face in caps:
        t = (cap - cx)/np.where(abs(dx) > 1e-12, dx, np.nan)
        rr = (cy+t*dy)**2 + (cz+t*dz)**2
        mask = (t >= NEAR) & (t < closest) & (rr < RUBBER_PROFILE[0][1]**2)
        closest[mask] = t[mask]
        label[mask] = face

    depth, paint, color = raster.depth[y, x], raster.paint[y, x], raster.color[y, x]
    inv_z = 1/closest
    writing = inv_z > depth + 1e-7
    depth[writing] = inv_z[writing]
    paint[writing] = label[writing] != 2
    tread = writing & (label == 0)
    if tread.any():
        t = closest[tread]
        color[tread] = _tread(cx+t*dx[tread], cy+t*dy[tread], cz+t*dz[tread],
                             slopes[tread], spin).clip(0, 255).astype(np.uint8)
    inner = writing & (label == 1)
    if inner.any():
        t = closest[inner]
        color[inner] = _inner_face(cy+t*dy[inner], cz+t*dz[inner], spin, side).clip(0, 255).astype(np.uint8)


@lru_cache(maxsize=8)
def _grain(seed):
    rng = np.random.default_rng(seed)
    fine = rng.normal(0, 1.5, (440, 196)).astype(np.float32)
    coarse = rng.normal(0, 2.2, (44, 20)).astype(np.float32)
    return fine + cv.resize(coarse, (196, 440), interpolation=cv.INTER_CUBIC)


def raster(P, spin, seed=17):
    """Return (x, y, BGR, depth) for a cropped underside layer, or None.

    Depth is in the input camera's homogeneous units. Zero marks transparent
    pixels. The depth-only shell and outer wheel face remain transparent.
    """
    matrix = np.asarray(P, dtype=np.float64)
    if matrix.shape != (3, 4) or not np.isfinite(matrix).all():
        raise ValueError("P must be a finite 3x4 perspective camera matrix")
    scale = np.linalg.norm(matrix[2, :3])
    if scale <= 0:
        raise ValueError("P must have a perspective depth row")
    matrix = matrix / scale
    try:
        inverse = np.linalg.inv(matrix[:, :3])
    except np.linalg.LinAlgError as exc:
        raise ValueError("P must have a finite camera center") from exc
    camera = -inverse @ matrix[:, 3]
    if camera[1] >= SILL_Y:
        return None
    bounds = _box(matrix, (-0.89, 0, -2.26), (0.89, 0.89, 2.24), (0, 0, WIDTH, HEIGHT))
    if bounds is None:
        return None

    image = _Raster(matrix, inverse, camera, bounds)
    for face in _chassis():
        image.face(*face)
    phase = math.remainder(float(spin), math.tau)
    for side, axle in product((-1, 1), AXLES):
        _wheel(image, side, axle, phase + 0.23 * axle)

    mask = image.paint
    if not mask.any():
        return None
    # Material-space wear follows the geometry through the roll.
    a, _, c = image.rays(slice(None), slice(None))
    safe_inv_depth = np.where(mask, image.depth, 1)
    u = (image.camera[0]+a/safe_inv_depth+0.94)*100
    v = (image.camera[2]+c/safe_inv_depth+2.26)*97
    grain = cv.remap(_grain(seed), u.astype(np.float32), v.astype(np.float32),
                     cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)
    image.color[mask] = np.rint(image.color[mask]+grain[mask, None]).clip(0, 255).astype(np.uint8)
    depth = np.zeros_like(image.depth)
    np.divide(scale, image.depth, where=mask, out=depth)
    return (*bounds[:2], image.color, depth)


def draw(frame, P, spin, seed=17):
    """Modify a 720×1280 uint8 BGR frame in place.

    P maps P6 local metres (lateral X, up Y, forward Z) to homogeneous pixel
    coordinates with positive depth in front of the camera. P supplies the
    rollover pose. Spin is wheel rotation in radians. Use raster() to compare
    depth against other vehicles and detached parts.
    """
    if frame.shape != (HEIGHT, WIDTH, 3) or frame.dtype != np.uint8:
        raise ValueError("frame must be a 720x1280 uint8 BGR NumPy array")
    layer = raster(P, spin, seed)
    if layer is None:
        return
    x, y, bgr, depth = layer
    mask = depth > 0
    roi = frame[y:y+depth.shape[0], x:x+depth.shape[1]]
    roi[mask] = bgr[mask]
