"""Export observable state and future labels as separate files at the film clock."""

from pathlib import Path

import numpy as np

from .rollover import CG, RATE, rotation


def export(result, folder):
    """Each training input is causal. Keep all variants of this case in one data split."""
    dst = Path(folder)
    dst.mkdir(exist_ok=True, parents=True)
    stride = RATE // 120
    cars = np.stack([result.a[:-1:stride], result.b[:-1:stride]], axis=1)
    d = result.damage[:-1:stride]
    angles = cars[:, :, [3, 12, 13]]
    world = np.array([[rotation(*pose) for pose in pair] for pair in angles])
    xyz = cars[:, :, [1, 2, 14]].copy()
    xyz[:, :, 2] += CG
    # Backward difference only. Do not leak the next frame into model inputs.
    velocity = np.zeros_like(xyz)
    velocity[1:] = np.diff(xyz, axis=0) * 120
    mask = np.arange(len(d)) > 0
    np.savez_compressed(
        dst / "states.npz",
        time=d[:, 0],
        xyz=xyz,
        rotation=world,
        velocity=velocity,
        velocity_valid=mask,
        damage=d[:, [5, 2, 12, 13, 14, 15]],
        load=d[:, [6, 11, 9]],
    )
    # Eight future frames at 120 fps. Max loads see transient sub-frame events.
    horizon = 8
    intervals = result.damage[1:, [6, 11, 9]].reshape(-1, stride, 3).max(axis=1)
    future = np.stack([intervals[i : i + horizon].max(axis=0) for i in range(len(d) - horizon)])
    np.savez_compressed(
        dst / "labels.npz",
        frame=np.arange(len(future)),
        future_peak_n=future,
        delta_xyz=xyz[horizon:] - xyz[:-horizon],
        delta_rotation=world[horizon:] @ np.swapaxes(world[:-horizon], 2, 3),
        delta_roof_set=d[horizon:, 12:16] - d[:-horizon, 12:16],
    )
