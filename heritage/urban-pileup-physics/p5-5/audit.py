#!/usr/bin/env python3
"""Audit the exported Tandem and Crush states without importing either solver."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from runpy import run_path

import numpy as np

RESEARCH = Path(__file__).resolve().parents[2]
STATE = ("t", "x", "y", "yaw", "vx", "vy", "r", "steer", "fl", "fr", "rl", "rr",
         "pitch", "roll", "z", "lf", "rf", "lr", "rrload")
REAR = ("time", "closure", "shortening", "force", "shear", "slip")
CRUSH = REAR + ("a_total", "b_total", "a_plastic", "b_plastic")
SIDE = ("time", "a_depth", "b_depth", "a_local_x", "b_local_x")
PART_PLASTIC = tuple(f"{part}_plastic" for part in ("beam", "box", "rail"))
LENGTH_EPS = 1e-6
FORCE_EPS = 1e-6
STATE_EPS = 1e-6
CLOCK_EPS = 2e-9
MOVIE_HZ = 120
MASS_KG = 1550.0


def read_csv(relative, expected):
    raw = (RESEARCH / relative).read_bytes()
    source = io.StringIO(raw.decode("utf-8-sig"))
    fields = tuple(field.strip() for field in source.readline().strip().split(","))
    if fields[:len(expected)] != expected or len(fields) != len(set(fields)):
        raise ValueError(f"{relative}: unexpected CSV header {fields}")
    values = np.loadtxt(source, delimiter=",", ndmin=2)
    if len(values) < 2 or values.shape[1] != len(fields) or not np.isfinite(values).all():
        raise ValueError(f"{relative}: incomplete or nonfinite data")
    steps = np.diff(values[:, 0])
    if np.any(steps <= 0) or np.max(abs(steps - np.median(steps))) > CLOCK_EPS:
        raise ValueError(f"{relative}: irregular sample clock")
    return dict(zip(fields, values.T)), {
        "file_relative_to_research": relative,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "samples": len(values),
        "columns": list(fields),
    }


def same_clock(reference, other):
    if reference.shape != other.shape or np.max(abs(reference - other)) > CLOCK_EPS:
        raise ValueError("State, pulse or control sample clocks differ")


def window(times, mask):
    indices = np.flatnonzero(mask)
    if not len(indices):
        return {"samples": 0, "episodes": []}
    episodes = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    frame_times = times[indices] * MOVIE_HZ
    aligned = np.isclose(frame_times, np.rint(frame_times), rtol=0, atol=1e-6)
    frames = np.rint(frame_times[aligned]).astype(int)
    frame_runs = np.split(frames, np.flatnonzero(np.diff(frames) != 1) + 1) if len(frames) else []
    return {
        "samples": len(indices),
        "first_s": float(times[indices[0]]),
        "last_s": float(times[indices[-1]]),
        "frame_ranges_120hz_inclusive": [[int(run[0]), int(run[-1])] for run in frame_runs],
        "episodes": [[float(times[run[0]]), float(times[run[-1]])] for run in episodes],
    }


def damage_state(times, depth, load=None):
    changed = abs(depth - depth[0]) > LENGTH_EPS
    increases = np.diff(depth) > LENGTH_EPS
    peak = int(np.argmax(depth))
    # Use the final value to detect the continuous plateau, even if earlier steps paused.
    outside_plateau = np.flatnonzero(abs(depth - depth[-1]) > LENGTH_EPS)
    plateau = int(outside_plateau[-1] + 1) if len(outside_plateau) else 0
    result = {
        "initial_m": float(depth[0]),
        "min_m": float(depth.min()),
        "peak_m": float(depth[peak]),
        "peak_s": float(times[peak]),
        "final_m": float(depth[-1]),
        "first_change_s": float(times[np.flatnonzero(changed)[0]]) if changed.any() else None,
        "final_plateau_from_s": float(times[plateau]),
        "final_plateau_drift_m": float(np.ptp(depth[plateau:])),
        "max_single_step_recovery_m": float(max(0, -np.diff(depth).min())),
        "largest_drop_from_previous_peak_m": float(np.max(np.maximum.accumulate(depth) - depth)),
    }
    if load is not None and load.any():
        first, last = map(int, np.flatnonzero(load)[[0, -1]])
        result.update(
            peak_deviation_before_load_m=float(np.max(abs(depth[:first] - depth[0])))
            if first else None,
            growth_samples_with_neither_current_nor_previous_load=int(
                np.count_nonzero(increases & ~(load[1:] | load[:-1]))
            ),
            first_unloaded_sample_s=float(times[last + 1]) if last + 1 < len(depth) else None,
            post_unload_span_m=float(np.ptp(depth[last + 1:])) if last + 1 < len(depth) else None,
            post_unload_samples=len(depth) - last - 1,
        )
    return result


def rear_pulse(pulse):
    times = pulse["time"]
    force = pulse["force"]
    load = force > FORCE_EPS
    closing = pulse["closure"] > LENGTH_EPS
    # Exported pose is sampled before the current row's force is applied.
    impulse = np.column_stack((force[:-1], pulse["shear"][:-1])) * np.diff(times)[:, None]
    checks = {
        "normal_force_nonnegative": bool(np.min(force) >= -FORCE_EPS),
        "positive_force_only_with_positive_logged_closure": bool(np.all(~load | closing)),
    }
    levels = {"combined_total": damage_state(times, pulse["shortening"], load)}
    if "a_plastic" in pulse:
        for vehicle in "ab":
            total = pulse[f"{vehicle}_total"]
            plastic = pulse[f"{vehicle}_plastic"]
            levels[f"{vehicle}_total"] = damage_state(times, total, load)
            levels[f"{vehicle}_plastic"] = damage_state(times, plastic, load)
            checks[f"{vehicle}_total_covers_nonnegative_plastic"] = bool(
                np.all(total >= plastic - LENGTH_EPS) and plastic.min() >= -LENGTH_EPS
            )
            components = [f"{vehicle}_{part}" for part in PART_PLASTIC]
            if all(key in pulse for key in components):
                for key in components:
                    levels[key] = damage_state(times, pulse[key], load)
                checks[f"{vehicle}_plastic_equals_sum_of_parts"] = bool(
                    np.max(abs(plastic - sum(pulse[key] for key in components))) <= LENGTH_EPS
                )
        checks["combined_total_equals_sum_of_local_totals"] = bool(
            np.max(abs(pulse["shortening"] - pulse["a_total"] - pulse["b_total"])) <= LENGTH_EPS
        )

    evaluated = ("a_plastic", "b_plastic") if "a_plastic" in pulse else ("combined_total",)
    if load.any():
        for key in evaluated:
            current = levels[key]
            checks[f"{key}_unchanged_before_load"] = (
                current["peak_deviation_before_load_m"] is not None
                and current["peak_deviation_before_load_m"] <= LENGTH_EPS
            )
            checks[f"{key}_frozen_after_unload"] = (
                current["post_unload_samples"] >= 2
                and current["post_unload_span_m"] <= LENGTH_EPS
            )
            checks[f"{key}_no_growth_without_load"] = (
                current["growth_samples_with_neither_current_nor_previous_load"] == 0
            )
            if key.endswith("_plastic"):
                checks[f"{key}_never_recovers"] = current["largest_drop_from_previous_peak_m"] <= LENGTH_EPS

    return {
        "load": window(times, load),
        "positive_logged_closure": window(times, closing),
        "max_logged_closure_m": float(pulse["closure"].max()),
        "final_logged_closure_m": float(pulse["closure"][-1]),
        "peak_force_n": float(force.max()),
        "impulse_world_x_y_ns": impulse.sum(axis=0).tolist(),
        "max_structure_force_difference_n": float(np.max(abs(force - pulse["structure_force"])))
        if "structure_force" in pulse else None,
        "damage": levels,
        "checks": checks,
    }


def side_pulse(pulse):
    times = pulse["time"]
    active = (pulse["a_depth"] > LENGTH_EPS) | (pulse["b_depth"] > LENGTH_EPS)
    return {
        "depth_activity": window(times, active),
        "damage": {f"{v}_depth": damage_state(times, pulse[f"{v}_depth"]) for v in "ab"},
        "local_x_active_min_max_m": {
            v: [float(pulse[f"{v}_local_x"][active].min()),
                float(pulse[f"{v}_local_x"][active].max())] for v in "ab"
        } if active.any() else None,
        "load_and_permanent_set": "unaudited_from_five_column_depth_schema",
    }


def world_velocity(car):
    cosine, sine = np.cos(car["yaw"]), np.sin(car["yaw"])
    return np.column_stack((cosine * car["vx"] - sine * car["vy"],
                            sine * car["vx"] + cosine * car["vy"]))


def side_event_comparison(cars, pulse, relative_event_file):
    raw = (RESEARCH / relative_event_file).read_bytes()
    event, = json.loads(raw)["13"]
    hit_time = event["t"]
    times = pulse["time"]
    after = int(np.searchsorted(times, hit_time))
    if not 0 < after < len(times):
        raise ValueError("Side contact event outside the state sample bracket")
    before = after - 1
    result = {
        "event_file": relative_event_file,
        "event_file_sha256": hashlib.sha256(raw).hexdigest(),
        "logged_event_s": hit_time,
        "state_samples_bracketing_event_s": times[[before, after]].tolist(),
        "logged_normal_b_to_a": event["normal_b_to_a"],
        "logged_normal_impulse_ns": event["jn"],
    }
    for name, car in zip("ab", cars):
        depth = pulse[f"{name}_depth"]
        velocity = world_velocity(car)
        impulse_velocity = np.array(event[f"impulse_on_{name}_world_ns"]) / MASS_KG
        result[name] = {
            "max_depth_before_event_m": float(np.max(depth[:after])),
            "depth_in_first_post_event_state_m": float(depth[after]),
            "local_x_max_error_from_logged_contact_m": float(
                np.max(abs(pulse[f"{name}_local_x"] - event[f"contact_{name}_body_m"][0]))
            ),
            "measured_world_velocity_step_xy_ms": (velocity[after] - velocity[before]).tolist(),
            "logged_world_impulse_divided_by_mass_xy_ms": impulse_velocity.tolist(),
        }
    return result


def pad_kinematics(a, b, pulse, pads):
    positions = []
    for car, (x, y) in zip((a, b), pads):
        cosine, sine = np.cos(car["yaw"]), np.sin(car["yaw"])
        positions.append(np.column_stack((car["x"] + x * cosine - y * sine,
                                          car["y"] + x * sine + y * cosine)))
    closure, slip = (positions[1] - positions[0]).T
    errors = {
        "max_closure_error_m": float(np.max(abs(closure - pulse["closure"]))),
        "max_slip_error_m": float(np.max(abs(slip - pulse["slip"]))),
    }
    return errors


def planar_clearance(cars, geometry, footprint_gap):
    rows = [np.column_stack([car[key] for key in STATE[:4]]) for car in cars]
    gap, *_ = footprint_gap(*rows, geometry)
    closest = int(gap.argmin())
    return {
        "min_rigid_footprint_clearance_m": float(gap[closest]),
        "min_clearance_sample_s": float(rows[0][closest, 0]),
        "terminal_rigid_footprint_clearance_m": float(gap[-1]),
        "overlap_samples": int(np.count_nonzero(gap < -LENGTH_EPS)),
    }


def compare_states(active, control, times, load):
    contact = np.flatnonzero(load)
    first = int(contact[0]) if len(contact) else 0
    last = int(contact[-1]) if len(contact) else 0
    after = min(last + 1, len(times) - 1)
    result = {"force_end_response_s": float(times[after]) if len(contact) else None}
    for vehicle, left, right in zip("ab", active, control):
        dv = world_velocity(left) - world_velocity(right)
        delta = {key: left[key] - right[key] for key in STATE[1:]}
        position = np.hypot(delta["x"], delta["y"])
        velocity_norm = np.linalg.norm(dv, axis=1)
        first_velocity = np.flatnonzero(velocity_norm > STATE_EPS)
        result[vehicle] = {
            "initial_max_abs_column_delta": float(max(abs(v[0]) for v in delta.values())),
            "max_abs_column_delta_through_first_force_sample": float(
                max(np.max(abs(v[:first + 1])) for v in delta.values())
            ) if len(contact) else None,
            "max_steer_delta_rad": float(np.max(abs(delta["steer"]))),
            "first_world_velocity_delta_s": float(times[first_velocity[0]]) if len(first_velocity) else None,
            "first_world_velocity_delta_xy_ms": dv[first_velocity[0]].tolist() if len(first_velocity) else None,
            "max_world_velocity_delta_during_response_ms": float(velocity_norm[first:after + 1].max())
            if len(contact) else None,
            "force_end_world_velocity_delta_xy_ms": dv[after].tolist() if len(contact) else None,
            "force_end_yaw_rate_delta_deg_s": float(np.degrees(delta["r"][after])) if len(contact) else None,
            "terminal_position_delta_xy_m": [float(delta["x"][-1]), float(delta["y"][-1])],
            "peak_position_delta_m": float(position.max()),
            "peak_yaw_rate_delta_deg_s": float(np.degrees(np.max(abs(delta["r"])))),
        }
    return result


def run_group(prefix, pulse_name, schema):
    locations = [f"{prefix}{vehicle}.csv" for vehicle in "ab"] + [pulse_name]
    missing = [path for path in locations if not (RESEARCH / path).is_file()]
    if missing:
        return None, None, {"status": "pending_inputs", "missing": missing}
    a, info_a = read_csv(locations[0], STATE)
    b, info_b = read_csv(locations[1], STATE)
    pulse, info_pulse = read_csv(locations[2], schema)
    same_clock(a["t"], b["t"])
    same_clock(a["t"], pulse["time"])
    result = side_pulse(pulse) if schema == SIDE else rear_pulse(pulse)
    result.update(
        status="measured",
        inputs=[info_a, info_b, info_pulse],
        sample_rate_hz=int(round(1 / np.median(np.diff(a["t"])))),
        time_range_s=[float(a["t"][0]), float(a["t"][-1])],
    )
    return (a, b), pulse, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON destination. Default prints to stdout.")
    args = parser.parse_args()
    old = "2026-12-28-tandem"
    current = "2026-12-28-crush"

    p4, pulse4, base = run_group(f"{old}/compliance/9", f"{old}/compliance/pulse.csv", REAR)
    p11, pulse11, p5 = run_group(f"{current}/contact/11", f"{current}/contact/11pulse.csv", CRUSH)
    p12, pulse12, ref = run_group(f"{current}/contact/12", f"{current}/contact/12pulse.csv", CRUSH)
    p13, pulse13, side = run_group(f"{current}/side/13", f"{current}/side/13pulse.csv", SIDE)
    side_event_file = f"{current}/side/events.json"
    if p13 is not None and (RESEARCH / side_event_file).is_file():
        side["event_comparison"] = side_event_comparison(p13, pulse13, side_event_file)

    avoid = {"status": "pending_inputs"}
    footprint_audit = RESEARCH / old / "audit/audit.py"
    old_motion = RESEARCH / old / "motion"
    if footprint_audit.is_file() and (old_motion / "summary.json").is_file():
        geometry_audit = run_path(str(footprint_audit))
        geometry = geometry_audit["geometry_from_metadata"](old_motion)
        gap = geometry_audit["footprint_gap"]
        if p13 is not None:
            side["reconstructed_rigid_footprint"] = planar_clearance(p13, geometry, gap)
        avoid_paths = [f"{old}/motion/4{v}.csv" for v in "ab"]
        if all((RESEARCH / path).is_file() for path in avoid_paths):
            cars, files = zip(*(read_csv(path, STATE) for path in avoid_paths))
            same_clock(cars[0]["t"], cars[1]["t"])
            avoid = {"status": "measured_geometry_only", "inputs": files,
                     **planar_clearance(cars, geometry, gap)}

    event_file = f"{old}/impact/events.json"
    if (RESEARCH / event_file).is_file():
        source = (RESEARCH / event_file).read_bytes()
        event = json.loads(source)["7"][0]
        pads = [event[f"contact_{v}_body_m"] for v in "ab"]
        for cars, pulse, report in ((p4, pulse4, base), (p11, pulse11, p5), (p12, pulse12, ref)):
            if cars is None:
                continue
            report["reconstructed_pad_kinematics"] = pad_kinematics(*cars, pulse, pads)
            report["reconstructed_pad_kinematics"]["pad_source"] = event_file
            report["reconstructed_pad_kinematics"]["pad_source_sha256"] = hashlib.sha256(source).hexdigest()

    off_paths = [f"{old}/impact/7{vehicle}-off.csv" for vehicle in "ab"]
    if p4 is not None and all((RESEARCH / path).is_file() for path in off_paths):
        off, files = zip(*(read_csv(path, STATE) for path in off_paths))
        for car in off:
            same_clock(pulse4["time"], car["t"])
        base["contact_off_reference"] = compare_states(
            p4, off, pulse4["time"], pulse4["force"] > FORCE_EPS
        )
        base["contact_off_reference"]["inputs"] = files
    pair = {"status": "pending_inputs"}
    if p11 is not None and p12 is not None:
        times = pulse11["time"]
        same_clock(times, pulse12["time"])
        pair = compare_states(p11, p12, times, pulse11["force"] > FORCE_EPS)
        impulse_difference = np.array(p5["impulse_world_x_y_ns"]) - ref["impulse_world_x_y_ns"]
        force_difference = np.column_stack((pulse11["force"] - pulse12["force"],
                                            pulse11["shear"] - pulse12["shear"]))
        changed_force = np.flatnonzero(np.linalg.norm(force_difference, axis=1) > FORCE_EPS)
        if len(changed_force):
            first = changed_force[0]
            pair["first_applied_force_delta_s"] = float(times[first])
            pair["first_applied_force_delta_xy_n"] = force_difference[first].tolist()
            if first + 1 < len(times):
                one_step = force_difference[first] * (times[first + 1] - times[first]) / MASS_KG
                pair["first_force_delta_times_dt_divided_by_mass_xy_ms"] = one_step.tolist()
                pair["checks"] = {
                    "both_velocity_deltas_first_detected_in_step_after_force_divergence": all(
                        pair[v]["first_world_velocity_delta_s"] == float(times[first + 1]) for v in "ab"
                    ),
                    "opposing_longitudinal_response_at_end_of_11_pulse": (
                        pair["a"]["force_end_world_velocity_delta_xy_ms"][0] < -STATE_EPS
                        and pair["b"]["force_end_world_velocity_delta_xy_ms"][0] > STATE_EPS
                    ) if p5["load"]["samples"] else False,
                }
        pair.update(
            status="measured",
            impulse_world_x_y_delta_ns=impulse_difference.tolist(),
            impulse_world_x_y_delta_divided_by_mass_ms=(impulse_difference / MASS_KG).tolist(),
        )

    result = {
        "scope": "exported simulated state only",
        "thresholds": {"length_m": LENGTH_EPS, "force_n": FORCE_EPS,
                       "world_velocity_ms": STATE_EPS, "sample_time_s": CLOCK_EPS},
        "p4_compliance": base,
        "p5_11": p5,
        "p5_12": ref,
        "p5_11_minus_12": pair,
        "p5_side_13": side,
        "p4_avoid_1": avoid,
    }
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
