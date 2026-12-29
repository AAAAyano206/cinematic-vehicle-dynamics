"""Precompute a local-space tempered side-window breakup for P6."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import Voronoi, cKDTree

WIDTH, HEIGHT = 0.85, 0.39
ROWS, COLS = 256, 512
HELD = 999.0
DEFAULT_SEED = 61228
DEFAULT_IMPACT = (-0.27, -0.08)
GRAVITY = np.array([0.0, 0.0, -9.81])
RECTANGLE = np.array([
    [-WIDTH / 2, -HEIGHT / 2], [WIDTH / 2, -HEIGHT / 2],
    [WIDTH / 2, HEIGHT / 2], [-WIDTH / 2, HEIGHT / 2],
])


def clip_cell(polygon, normal, offset):
    """Keep points on the seed's side of a Voronoi bisector."""
    distance = polygon @ normal - offset
    inside = distance <= 0.0
    clipped = []
    for i, point in enumerate(polygon):
        j = i - 1
        if inside[i] != inside[j]:
            fraction = distance[j] / (distance[j] - distance[i])
            clipped.append(polygon[j] + fraction * (point - polygon[j]))
        if inside[i]:
            clipped.append(point)
    return np.array(clipped)


def cross_edges(polygon):
    x, z = polygon.T
    return x * np.roll(z, -1) - z * np.roll(x, -1)


def outline(polygon):
    """Keep corners where possible, with clockwise x,z winding for a +y face."""
    polygon = polygon[::-1].copy()
    while len(polygon) > 8:
        previous = np.roll(polygon, 1, axis=0)
        following = np.roll(polygon, -1, axis=0)
        a, b = (polygon - previous).T, (following - polygon).T
        corner = np.argmin(np.abs(a[0] * b[1] - a[1] * b[0]))
        polygon = np.delete(polygon, corner, axis=0)
    while len(polygon) < 8:
        following = np.roll(polygon, -1, axis=0)
        longest = np.argmax(np.sum((following - polygon) ** 2, axis=1))
        midpoint = (polygon[longest] + following[longest]) / 2
        polygon = np.insert(polygon, longest + 1, midpoint, axis=0)
    return polygon


def tessellate(rng):
    nx, nz = 27, 12
    size = np.array([WIDTH / nx, HEIGHT / nz])
    grid = np.stack(np.meshgrid(np.arange(nx), np.arange(nz)), axis=-1)
    seeds = (grid.reshape(-1, 2) + rng.uniform(0.08, 0.92, (nx * nz, 2))) * size
    seeds -= [WIDTH / 2, HEIGHT / 2]
    neighbors = [[] for _ in seeds]
    for i, j in Voronoi(seeds).ridge_points:
        neighbors[i].append(j)
        neighbors[j].append(i)
    centers, areas, vertices, edges, rim = [], [], [], [], []
    for i, point in enumerate(seeds):
        polygon = RECTANGLE
        for j in sorted(neighbors[i]):
            normal = seeds[j] - point
            offset = normal @ ((seeds[j] + point) / 2)
            polygon = clip_cell(polygon, normal, offset)
        cross = cross_edges(polygon)
        area = cross.sum() / 2
        center = ((polygon + np.roll(polygon, -1, axis=0)) * cross[:, None]).sum(axis=0)
        centers.append(center / (6 * area))
        areas.append(area)
        vertices.append(outline(polygon))
        rim.append(np.isclose(np.abs(polygon), [WIDTH / 2, HEIGHT / 2]).any())
        for j in sorted(neighbors[i]):
            if j <= i:
                continue
            normal = seeds[j] - point
            on_bisector = np.isclose((polygon - (seeds[j] + point) / 2) @ normal,
                                     0.0, atol=1e-10)
            if on_bisector.sum() >= 2:
                edges.append((i, j))

    x = WIDTH * (0.5 - (np.arange(COLS) + 0.5) / COLS)
    z = HEIGHT * (0.5 - (np.arange(ROWS) + 0.5) / ROWS)
    pixels = np.stack(np.meshgrid(x, z), axis=-1)
    label = cKDTree(seeds).query(pixels)[1].astype(np.int32)
    centers = np.array(centers)
    return seeds, label, centers, np.array(areas), np.array(vertices) - centers[:, None], edges, np.array(rim)


def fracture(rng, seeds, centers, edges, rim, impact):
    edge_start, edge_end = np.array(edges).T
    transit = np.linalg.norm(centers[edge_start] - centers[edge_end], axis=1)
    transit *= rng.uniform(0.8, 1.25, len(edges)) / 32.0
    count = len(centers)
    graph = csr_matrix((transit, (edge_start, edge_end)), shape=(count, count))
    source = cKDTree(seeds).query(impact)[1]
    crack = dijkstra(graph, directed=False, indices=source)
    radial = centers - impact
    distance = np.linalg.norm(radial, axis=1)
    radial /= np.maximum(distance[:, None], 1e-9)

    # Speed decays away from the local event. Most pieces leave toward +y.
    impulse = np.exp(-distance / 0.34)
    outside = rng.random(count) < 0.75
    side = np.where(outside, 1.0, -1.0)
    velocity = rng.normal(0.0, [0.22, 0.0, 0.20], (count, 3))
    velocity[:, [0, 2]] += radial * (0.45 + 1.25 * impulse[:, None])
    velocity[:, 1] = side * (0.28 + 2.8 * impulse) * rng.uniform(0.64, 1.29, count)
    spin = rng.normal(0.0, 14.0, (count, 3)).clip(-36.0, 36.0)
    release = crack + rng.uniform(0.003, 0.027, count)
    held = rim & (rng.random(count) < 0.20)
    delayed = (~held) & (rng.random(count) < np.where(rim, 0.65, 0.19))
    release[delayed] = crack[delayed] + rng.uniform(0.075, 0.30, delayed.sum())
    # Later pieces slide more gently out of the frame.
    velocity[delayed] *= 0.55
    spin[delayed] *= 0.55

    neighbors = [[] for _ in centers]
    for i, j in edges:
        neighbors[i].append(j)
        neighbors[j].append(i)
    available = ~held
    clusters = []
    for anchor in rng.permutation(count):
        candidates = [j for j in neighbors[anchor] if available[j]]
        if not available[anchor] or len(candidates) < 2:
            continue
        members = np.array([anchor, *rng.permutation(candidates)[:rng.integers(2, 5)]])
        available[members] = False
        # Share a release instant and give adjacent pieces coherent launch velocities.
        release[members] = max(release[members].max(), crack[members].max() + 0.008)
        offset = centers[members] - centers[members].mean(axis=0)
        offsets_3d = np.column_stack((offset[:, 0], np.zeros(len(members)), offset[:, 1]))
        angular = spin[anchor] * 0.22
        velocity[members] = velocity[anchor] + np.cross(angular, offsets_3d)
        spin[members] = angular + rng.normal(0.0, 1.4, (len(members), 3))
        clusters.append(members)
        if len(clusters) == 12:
            break
    release[held] = HELD
    velocity[held] = 0.0
    spin[held] = 0.0
    return crack, release, velocity, spin, clusters, source


def ballistic(position, velocity, elapsed, drag):
    """World-aligned reference with still air, gravity and linear drag."""
    terminal = GRAVITY / drag
    displacement_time = -np.expm1(-drag * elapsed) / drag
    return position + terminal * elapsed + (velocity - terminal) * displacement_time


def check(data, clusters, source):
    label, centers, area, crack, release, velocity, spin, verts = (
        data[name] for name in ("label", "centers", "area", "crack", "release",
                                "velocity", "spin", "verts")
    )
    count = len(centers)
    shapes = ((ROWS, COLS), (count, 2), (count,), (count,), (count,),
              (count, 3), (count, 3), (count, 8, 2))
    assert 250 <= count <= 400
    for array, shape in zip(data.values(), shapes):
        assert array.shape == shape and np.isfinite(array).all()
    assert label.dtype == np.int32 and np.array_equal(np.unique(label), np.arange(count))
    assert (area > 0).all() and np.isclose(area.sum(), WIDTH * HEIGHT, rtol=0, atol=1e-7)
    assert (np.abs(verts + centers[:, None]) <= np.array([WIDTH, HEIGHT]) / 2 + 1e-7).all()
    mesh_area = np.array([-cross_edges(polygon).sum() / 2 for polygon in verts.astype(float)])
    assert (mesh_area > 0).all() and (mesh_area <= area + 1e-8).all()
    assert crack[source] == 0 and (np.delete(crack, source) > 0).all()
    moving = release != HELD
    assert (release[moving] > crack[moving]).all()
    assert np.all(velocity[~moving] == 0) and np.all(spin[~moving] == 0)
    assert (velocity[moving, 1] > 0).any() and (velocity[moving, 1] < 0).any()
    assert (~moving).any() and (release[moving] - crack[moving] > 0.07).any()
    assert all(np.ptp(release[members]) == 0 for members in clusters)

    print(f"N={count}, label={label.shape} {label.dtype}, area={area.sum():.6f} m²")
    print(f"area cm² min/median/max={area.min()*1e4:.3f}/{np.median(area)*1e4:.3f}/{area.max()*1e4:.3f}"
          f", 8-vertex area retained={mesh_area.sum()/area.astype(float).sum():.4%}")
    print(f"crack={crack.min():.6f}..{crack.max():.6f} s, "
          f"release={release[moving].min():.6f}..{release[moving].max():.6f} s, "
          f"held={np.count_nonzero(~moving)}, delay≥70ms={np.count_nonzero(moving & (release-crack >= .07))}")
    print(f"out={np.count_nonzero(velocity[:, 1] > 0)}, in={np.count_nonzero(velocity[:, 1] < 0)}, "
          f"clusters={len(clusters)}, clustered shards={sum(map(len, clusters))}")
    for sign, drag in ((1, 1.25), (-1, 0.65)):
        candidates = np.flatnonzero(moving & (velocity[:, 1] * sign > 0))
        index = candidates[np.argmin(release[candidates])]
        x, z = centers[index].astype(float)
        position = np.array([x, 0.0, z])
        impulse = velocity[index].astype(float)
        elapsed = 0.2
        end = ballistic(position, impulse, elapsed, drag)
        assert np.array_equal(ballistic(position, impulse, 0.0, drag), position)
        assert 0 < end[1] * sign < impulse[1] * sign * elapsed
        assert end[2] < position[2] + impulse[2] * (-np.expm1(-drag * elapsed) / drag)
        print(f"shard={index}, release={release[index]:.6f} s, drag={drag:.2f} s^-1, "
              f"p0={position.round(4).tolist()}, v0={impulse.round(4).tolist()}, "
              f"p(+{elapsed:.2f} s)={end.round(4).tolist()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--impact", type=float, nargs=2, default=DEFAULT_IMPACT,
                        metavar=("X", "Z"), help="event point in local metres")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("glass.npz"))
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    impact = np.asarray(args.impact)
    if not np.all(np.abs(impact) <= [WIDTH / 2, HEIGHT / 2]):
        parser.error("--impact must be inside the window")

    start = perf_counter()
    rng = np.random.default_rng(args.seed)
    seeds, label, centers, area, verts, edges, rim = tessellate(rng)
    crack, release, velocity, spin, clusters, source = fracture(rng, seeds, centers, edges, rim, impact)
    data = dict(label=label, centers=centers, area=area, crack=crack, release=release,
                velocity=velocity, spin=spin, verts=verts)
    data = {name: array if name == "label" else array.astype(np.float32)
            for name, array in data.items()}
    check(data, clusters, source)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        output = Path(temporary) / "glass.npz"
        np.savez_compressed(output, **data)
        with np.load(output, allow_pickle=False) as loaded:
            assert loaded.files == list(data)
            assert all(np.array_equal(loaded[name], array) for name, array in data.items())
        output.replace(args.output)
    print(f"elapsed={perf_counter() - start:.3f} s, output={args.output.name}")


if __name__ == "__main__":
    main()
