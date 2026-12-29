"""Replay only. Compare two contact representations on one trajectory, in metres."""
import numpy as np
from cinematic_vehicle_dynamics import rollover as rig


def distances(rows, local, curb):
    """Return signed prism-plane maxima. Negative means inside, not pressure."""
    geom = rig.curb_geometry(curb)
    for row in rows:
        rotation = rig.rotation(*row[[3, 12, 13]])
        points = local @ rotation.T + row[[1, 2, 14]] + [0., 0., rig.CG]
        yield rig.curb_contact(points, np.zeros_like(points), curb, *geom)[2]


def audit(result, tread):
    # Draw order FR FL RR RL; rig order FL FR RL RR.
    if tread.shape != (4, 1440, 3) or not np.isfinite(tread).all():
        raise ValueError("expected four finite tread sections of 120 x 12 points")
    tread = tread[[1, 0, 3, 2]]
    hubs = (tread.min(1) + tread.max(1)) / 2
    if not np.allclose(hubs[:, :2], [[1.47, .7175], [1.47, -.7175],
                                       [-1.28, .7175], [-1.28, -.7175]], atol=.001):
        raise ValueError("wheel placement or draw order changed")
    hits = np.flatnonzero(result.damage[:, 11] > 0)
    if not len(hits):
        raise ValueError("no recorded curb impulse")
    start, end = max(round(rig.HANDOFF * rig.RATE), hits.min()-48), hits.max()+49
    ticks = np.arange(start, end)
    rows = result.a[ticks]
    curb = rig.Curb()
    proxy = np.array(list(distances(rows, rig.TRIP_POINTS, curb)))
    surface = np.array(list(distances(rows, tread.reshape(-1, 3), curb)))
    surface = surface.reshape(len(rows), 4, -1).min(2)
    shifted = tread.copy()
    shifted[:, :, 0] += (rig.WHEEL_X - np.array([1.47, 1.47, -1.28, -1.28]))[:, None]
    aligned = np.array(list(distances(rows, shifted.reshape(-1, 3), curb)))
    aligned = aligned.reshape(len(rows), 4, -1).min(2)
    flags = result.damage[ticks, 11] > 0
    samples = np.column_stack((ticks, flags, proxy, surface, aligned))
    records = []
    for group in np.split(hits, np.flatnonzero(np.diff(hits) > 1)+1):
        idx = np.searchsorted(ticks, group)
        wheel = int(proxy[idx].min(0).argmin())
        def exposed_frames(distance):
            mismatch = (ticks % 10 == 0) & (proxy[:, wheel] >= 0) & (distance[:, wheel] < 0)
            return (ticks[mismatch] // 10).tolist()

        def first_tick(distance):
            inside = ticks[distance[:, wheel] < 0]
            return int(inside[0]) if len(inside) else None

        records.append(dict(
            ticks=[int(group.min()), int(group.max())], wheel=['FL','FR','RL','RR'][wheel],
            sample_count=len(group), proxy_min_mm=round(float(proxy[idx, wheel].min()*1000), 3),
            tread_min_mm=round(float(surface[idx, wheel].min()*1000), 3),
            overlap_samples=int((surface[idx, wheel] < 0).sum()),
            first_tread_inside_tick=first_tick(surface),
            first_aligned_inside_tick=first_tick(aligned),
            tread_only_frames=exposed_frames(surface),
            aligned_only_frames=exposed_frames(aligned)))
    return records, samples
