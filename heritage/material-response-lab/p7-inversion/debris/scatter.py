"""Ground sparks and detached window glass for the P7 compositor."""

import math
from dataclasses import dataclass

import cv2 as cv
import numpy as np


_DT = 1.0 / 120
_GRAVITY = 9.81
_SHARD_LIFE = 168
_SPARK_DRAG = math.exp(-4.5 * _DT)
_AIR_DRAG = math.exp(-0.70 * _DT)
_ROAD_DRAG = math.exp(-8.0 * _DT)
_TANGENT = [0, 2]
_SUBPIXELS = 16


@dataclass
class _Spark:
    position: np.ndarray
    velocity: np.ndarray
    born: int
    lifetime: int
    intensity: float


@dataclass
class _Shard:
    position: np.ndarray
    velocity: np.ndarray
    born: int
    radius: float
    phase: float
    spin: float
    restitution: float
    rebounds: int = 0
    settled: bool = False


def _advance_shard(shard):
    pos, vel = shard.position, shard.velocity
    if shard.settled:
        vel *= _ROAD_DRAG
        pos += vel * _DT
        return

    vel[_TANGENT] *= _AIR_DRAG
    next_height = pos[1] + (vel[1] - 0.5 * _GRAVITY * _DT) * _DT
    if next_height >= 0:
        pos += vel * _DT
        pos[1] = next_height
        vel[1] -= _GRAVITY * _DT
        return

    impact_time = (vel[1] + math.sqrt(vel[1] ** 2 + 2 * _GRAVITY * pos[1])) / _GRAVITY
    remaining = _DT - impact_time
    pos[_TANGENT] += vel[_TANGENT] * impact_time
    vel[_TANGENT] *= 0.61
    upward = (impact_time * _GRAVITY - vel[1]) * shard.restitution
    if upward < 0.15 or shard.rebounds == 2:
        shard.settled = True
        pos[1] = 0.0
        vel[1] = 0.0
    else:
        shard.rebounds += 1
        pos[1] = (upward - 0.5 * _GRAVITY * remaining) * remaining
        vel[1] = upward - _GRAVITY * remaining
    pos[_TANGENT] += vel[_TANGENT] * remaining


def _add_shape(frame, points, color):
    height, width = frame.shape[:2]
    low = np.maximum(np.floor(points.min(axis=0)).astype(int) - 2, 0)
    high = np.minimum(np.ceil(points.max(axis=0)).astype(int) + 3, [width, height])
    x0, y0 = low
    x1, y1 = high
    if x0 >= x1 or y0 >= y1:
        return
    patch = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
    vertices = np.rint((points - low) * _SUBPIXELS).astype(np.int32)
    if len(points) == 2:
        cv.line(patch, tuple(vertices[0]), tuple(vertices[1]), color, 1, cv.LINE_AA, 4)
    else:
        cv.fillConvexPoly(patch, vertices, color, cv.LINE_AA, 4)
    region = frame[y0:y1, x0:x1]
    cv.add(region, patch, dst=region)


class Scatter:
    """Advance and composite one chronological 120 fps stream, in place.

    Positions are absolute world metres (x forward, y up, z lateral), with
    a flat road at y=0. P maps those same absolute coordinates to the frame.
    Provide a new instance for each replay. Repeated indices reproject the
    current state without consuming another event. Skips only age existing
    particles, so feed all frames to preserve contact and glass release events.
    """

    def __init__(self, seed=29):
        spark_seed, glass_seed = np.random.SeedSequence(seed).spawn(2)
        self._spark_rng = np.random.default_rng(spark_seed)
        self._glass_rng = np.random.default_rng(glass_seed)
        self._sparks = []
        self._shards = []
        self._index = None
        self._spark_budget = 0.75

    def _advance(self, index):
        self._sparks = [spark for spark in self._sparks if index - spark.born < spark.lifetime]
        self._shards = [shard for shard in self._shards if index - shard.born < _SHARD_LIFE]
        for _ in range(index - self._index):
            for spark in self._sparks:
                spark.velocity *= _SPARK_DRAG
                spark.velocity[1] -= _GRAVITY * _DT
                spark.position += spark.velocity * _DT
                if spark.position[1] < 0.0:
                    spark.position[1] = 0.0
                    spark.velocity[1] = 0.0
            for shard in self._shards:
                _advance_shard(shard)
            if not self._sparks and not self._shards:
                break

    def _emit_sparks(self, index, contact, velocity, load):
        tangent = velocity[_TANGENT]
        speed = float(np.linalg.norm(tangent))
        if contact is None or not (load > 0.0 and speed >= 0.45):
            self._spark_budget = 0.75
            return
        origin = np.asarray(contact, dtype=float).copy()
        # A reported roof point must actually be close to the road plane.
        if not np.isfinite(origin).all() or abs(origin[1]) > 0.075:
            self._spark_budget = 0.75
            return
        origin[1] = max(0.0, origin[1])
        rate = min(4.0, math.log1p(load / 2200.0) * min(speed / 11.0, 1.65))
        self._spark_budget += rate
        count = int(self._spark_budget)
        self._spark_budget -= count
        side = np.array([-tangent[1], tangent[0]]) / speed
        rng = self._spark_rng
        for _ in range(count):
            kick = np.zeros(3)
            kick[_TANGENT] = tangent * rng.uniform(0.53, 0.82) + side * rng.uniform(-1.6, 1.6)
            kick[1] = rng.uniform(0.14, 0.72)
            lifetime = int(rng.integers(7, 19))
            intensity = rng.uniform(0.53, 1.0)
            self._sparks.append(_Spark(origin.copy(), kick, index, lifetime, intensity))

    def _emit_glass(self, index, glass, velocity):
        if glass is None:
            return
        points = np.asarray(glass, dtype=float).reshape(-1, 3)
        points = points[np.isfinite(points).all(axis=1) & (points[:, 1] >= 0.0)]
        # A visual sample of the source release keeps dense window grids affordable.
        count = min(len(points), 18, 108 - len(self._shards))
        if not count:
            return
        rng = self._glass_rng
        if count < len(points):
            points = points[np.sort(rng.choice(len(points), count, replace=False))]
        for point in points:
            kick = velocity.copy()
            kick[0] += rng.uniform(-1.8, 0.8)
            kick[1] += rng.uniform(-1.0, 0.35)
            kick[2] += rng.uniform(-1.8, 1.8)
            shard = _Shard(point.copy(), kick, index, rng.uniform(0.005, 0.019),
                           rng.uniform(0, math.tau), rng.uniform(-44.0, 44.0),
                           rng.uniform(0.33, 0.45))
            self._shards.append(shard)

    def _paint(self, frame, projection, index):
        particles = [*self._sparks, *self._shards]
        if not particles:
            return
        positions = np.array([particle.position for particle in particles])
        camera = positions @ projection[:, :3].T + projection[:, 3]
        near = max(1e-8, 0.25 * np.linalg.norm(projection[2, :3]))
        height, width = frame.shape[:2]
        for particle, pixel in zip(particles, camera):
            depth = pixel[2]
            if not np.isfinite(pixel).all() or depth <= near:
                continue
            center = pixel[:2] / depth
            if not (-14 < center[0] < width + 14 and -14 < center[1] < height + 14):
                continue
            jacobian = (projection[:2, :3] - center[:, None] * projection[2, :3]) / depth
            age = index - particle.born
            if isinstance(particle, _Spark):
                streak = jacobian @ particle.velocity * (_DT * 0.52)
                streak *= min(1.0, 11.0 / max(float(np.linalg.norm(streak)), 1e-6))
                # The head is exactly on the source at birth, with no pre-release trail.
                points = np.array([center, center - streak * min(1, age)])
                fade = (1.0 - age / particle.lifetime) ** 1.5 * particle.intensity
                color = tuple(round(channel * fade) for channel in (68, 155, 246))
            else:
                angle = particle.phase + age * _DT * particle.spin
                radius = float(np.clip(particle.radius * np.linalg.norm(jacobian[0]), 0.48, 3.5))
                axis = np.array([math.cos(angle), math.sin(angle)]) * radius
                cross = np.array([-axis[1], axis[0]]) * 0.52
                points = np.array([center + axis, center + cross, center - axis * 0.8, center - cross])
                glint = abs(math.cos(angle * 1.31)) ** 12
                fade = min(1.0, (_SHARD_LIFE - age) / 34)
                intensity = (13 + 92 * glint) * fade * (0.34 if particle.settled else 1.0)
                color = tuple(round(intensity * value) for value in (1.08, 1.0, 0.9))
            _add_shape(frame, points, color)

    def draw(self, frame, P, index, contact, velocity, load, glass):
        """Draw on a uint8 BGR frame with velocity in m/s and load in N.

        Contact is the roof-road contact position or None. Glass is an Nx3
        batch of newly detached window pieces or None.
        """
        index = int(index)
        if self._index is None or index > self._index:
            if self._index is not None:
                self._advance(index)
            velocity = np.asarray(velocity, dtype=float)
            self._emit_sparks(index, contact, velocity, float(load))
            self._emit_glass(index, glass, velocity)
            self._index = index
        elif index < self._index:
            raise ValueError("Scatter frame indices must be monotonic")
        self._paint(frame, np.asarray(P, dtype=float), index)
