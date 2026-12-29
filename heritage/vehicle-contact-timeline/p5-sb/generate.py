#!/usr/bin/env python3
"""Recompute P4 case 13 and the body-local side deformation trace."""

import json
from dataclasses import asdict
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

OUT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(OUT.parents[1] / "2026-12-28-tandem" / "motion"))
import generate as p4

DRIVERS = (
    p4.Driver(3.7, 3.45, 24.0, .135, lanes=((.60, 1.82, 1.95), (1.82, 3.12, 3.85))),
    p4.Driver(0., 0., 24.05, .135, lanes=((1.55, 2.50, -.70),)),
)
RESTITUTION = .45
LOAD_TIME = .065
UNLOAD_TIME = .125
PEAK_DEPTHS = np.array([.075, .180])
RESIDUAL_DEPTHS = np.array([.056, .135])


def smoothstep(value):
    fraction = np.clip(value, 0., 1.)
    return fraction**2 * (3. - 2. * fraction)


def write_pulse(path, times, hit):
    elapsed = times - hit["t"]
    growth = smoothstep(elapsed / LOAD_TIME)
    rebound = smoothstep((elapsed - LOAD_TIME) / UNLOAD_TIME)
    depth = growth[:, None] * PEAK_DEPTHS - rebound[:, None] * (PEAK_DEPTHS - RESIDUAL_DEPTHS)
    centers = np.tile(
        [hit["contact_a_body_m"][0], hit["contact_b_body_m"][0]], (len(times), 1)
    )
    samples = np.column_stack((times, depth, centers))
    header = "time,a_depth,b_depth,a_local_x,b_local_x"
    np.savetxt(path, samples, delimiter=",", header=header, comments="", fmt="%.9f")
    actual = np.loadtxt(path, delimiter=",", skiprows=1)
    assert actual.shape == (4801, 5)
    assert np.isfinite(actual).all()
    assert np.allclose(actual[:, 0], times, rtol=0, atol=5.1e-10)
    assert not actual[times < hit["t"], 1:3].any()
    assert np.all(actual[:, 1:3] >= 0)
    assert np.all(actual[elapsed >= LOAD_TIME + UNLOAD_TIME, 1:3] == RESIDUAL_DEPTHS)
    assert np.all(actual[:, 3:] == actual[0, 3:])


def main():
    start = perf_counter()
    original = p4.RESTITUTION
    p4.RESTITUTION = RESTITUTION
    try:
        tracks, diagnostics, events = p4.simulate(DRIVERS)
        fine, _, fine_events = p4.simulate(DRIVERS, hz=2400)
        off, _, _ = p4.simulate(DRIVERS, contact=False)
    finally:
        p4.RESTITUTION = original
    assert len(events) == len(fine_events) == 1
    hit = events[0]
    pair = p4.pair_metrics(tracks, events)
    disabled = p4.pair_metrics(off, [])
    exact = tracks[0, :, 0] < hit["t"]
    assert np.array_equal(tracks[:, exact], off[:, exact])
    assert pair["overlap_sample_count"] == 0 and disabled["overlap_sample_count"] > 0
    assert hit["contact_a_body_m"][1] < -.85 and hit["contact_b_body_m"][1] > .85
    assert hit["contact_b_body_m"][0] > 1.9 and abs(hit["normal_b_to_a"][1]) > .95
    assert pair["dy_end_m"] > 4 and np.max(np.abs(np.degrees(tracks[:, :, 3]))) < 15
    for states in tracks:
        assert np.all(np.diff(states[:, 1]) > 0)

    files = {}
    for car, rows, diag in zip("ab", tracks, diagnostics):
        filename = f"13{car}.csv"
        digest, checks = p4.write_csv(OUT / filename, rows, diag)
        files[filename] = {"sha256": digest, "validation": checks}
    pulse = OUT / "13pulse.csv"
    write_pulse(pulse, tracks[0, :, 0], hit)
    files[pulse.name] = {"sha256": p4.sha256(pulse.read_bytes()).hexdigest()}
    (OUT / "events.json").write_text(json.dumps({"13": events}, indent=2) + "\n")
    files["events.json"] = {"sha256": p4.sha256((OUT / "events.json").read_bytes()).hexdigest()}

    y_delta = tracks[0, :, 2] - tracks[1, :, 2]
    measured_times = [hit["t"], 2., 2.25, 2.5, 3., 4.]
    gap_at_times = {}
    for time in measured_times:
        index = min(round(time * 1200), tracks.shape[1] - 1)
        gap_at_times[str(round(time, 6))] = {
            "sample_time_s": tracks[0, index, 0],
            "cg_lateral_delta_m": y_delta[index],
            "rounded_body_clearance_m": p4.signed_contact(*tracks[:, index, 1:4])[0],
        }
    report = {
        "drivers": dict(zip("ab", map(asdict, DRIVERS))),
        "restitution": RESTITUTION,
        "p4_restitution": original,
        "p4_source_sha256": p4.sha256(Path(p4.__file__).read_bytes()).hexdigest(),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "pair": pair,
        "contact_disabled": disabled,
        "identical_pre_contact_samples": int(exact.sum()),
        "sampled_clearance_by_time": gap_at_times,
        "peak_absolute_yaw_deg": np.max(np.abs(np.degrees(tracks[:, :, 3])), axis=1).tolist(),
        "peak_absolute_lateral_slip_deg": np.max(np.abs(np.degrees(
            np.arctan2(tracks[:, :, 5], tracks[:, :, 4])
        )), axis=1).tolist(),
        "minimum_forward_speed_ms": np.min(tracks[:, :, 4], axis=1).tolist(),
        "minimum_wheel_load_n": np.min(tracks[:, :, 15:], axis=(1, 2)).tolist(),
        "half_step": {
            "contact_count": len(fine_events),
            "event_time_error_s": abs(fine_events[0]["t"] - hit["t"]),
            "impulse_error_ns": abs(fine_events[0]["jn"] - hit["jn"]),
            "peak_position_error_m": np.linalg.norm(tracks[:, :, 1:3] - fine[:, ::2, 1:3], axis=2).max(),
        },
        "damage_proxy": {
            "load_time_s": LOAD_TIME,
            "unload_time_s": UNLOAD_TIME,
            "peak_depths_m": PEAK_DEPTHS.tolist(),
            "residual_depths_m": RESIDUAL_DEPTHS.tolist(),
        },
        "files": files,
        "execution_seconds": round(perf_counter() - start, 3),
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
