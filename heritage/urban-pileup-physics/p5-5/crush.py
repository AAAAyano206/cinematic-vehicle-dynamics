#!/usr/bin/env python3
"""Repeat P4.6 with an irreversible series crush law and a stiffness control."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
P4 = HERE.parents[1] / "2026-12-28-tandem"
sys.dont_write_bytecode = True
sys.path.insert(0, str(P4 / "impact"))
from generate import DRIVERS, motion  # noqa: E402

EVENTS = P4 / "impact" / "events.json"
EVENT = json.loads(EVENTS.read_text())["7"][0]
PADS = tuple(np.array(EVENT[f"contact_{car}_body_m"]) for car in "ab")
P4_PULSE = P4 / "compliance" / "pulse.py"
NAMES = ("a_beam", "a_box", "a_rail", "b_beam", "b_box", "b_rail")
# SI units: elastic stiffness N/m, initial yield N, plastic hardening N/m.
ELASTIC = np.array([18., 15., 19., 15., 12., 17.]) * 1e6
YIELD = np.array([45., 54., 75., 39., 46., 70.]) * 1e3
HARDENING = np.array([2.30, 1.15, 2.15, 1.80, .90, 1.95]) * 1e6
COMPLIANCE = (1. / ELASTIC).sum()
FROZEN_STIFFNESS = 1. / COMPLIANCE
PAD_WINDOW_M = .10
FRICTION = .3
SHEAR_DAMPING = 34000.
CONTACT_HEIGHT_ARM_M = .206
PITCH_INERTIA = 2150.
ROLL_INERTIA = 645.
EXPORT_HZ = 1200
DURATION = 4
PULSE_HEADER = (
    "time,closure,shortening,force,shear,slip,a_total,b_total,a_plastic,b_plastic,"
    + ",".join(name + "_plastic" for name in NAMES)
    + ",structure_force,plastic_work_j,pad_gap,elastic_energy_j"
)
PULSE_COLUMNS = {name: index for index, name in enumerate(PULSE_HEADER.split(","))}


def series_update(depth, previous):
    """Exact inversion of sum(F/k + max(p_old, (F-Y)/H))."""
    elastic_depth = depth - previous.sum()
    if elastic_depth <= 0.:
        return 0., previous
    thresholds = YIELD + HARDENING * previous
    offset = 0.
    compliance = COMPLIANCE
    for part in np.argsort(thresholds):
        force = (elastic_depth + offset) / compliance
        if force <= thresholds[part]:
            break
        compliance += 1. / HARDENING[part]
        offset += thresholds[part] / HARDENING[part]
    force = (elastic_depth + offset) / compliance
    plastic = np.maximum(previous, (force - YIELD) / HARDENING)
    return force, plastic


def impulse_step(state, arm, impulse):
    """Apply P4's common-point linear and angular impulse before tire integration."""
    local = motion.rotate(-state[2], impulse)
    state[3:5] += local / motion.p3.MASS
    state[5] += motion.cross(arm, impulse) / motion.p3.YAW_INERTIA
    state[15] += local[0] * CONTACT_HEIGHT_ARM_M / PITCH_INERTIA
    state[17] += local[1] * CONTACT_HEIGHT_ARM_M / ROLL_INERTIA


def solve(hz, mode, drivers=DRIVERS):
    dt = 1. / hz
    times = np.arange(DURATION * hz + 1) * dt
    commands = [motion.prepare_commands(driver, np.arange(2 * len(times) - 1) * dt / 2)
                for driver in drivers]
    states = [motion.initialize(driver) for driver in drivers]
    data = np.empty((2, len(times), 19))
    pulse = np.empty((len(times), len(PULSE_HEADER.split(","))))
    plastic = np.zeros(len(NAMES))
    work = 0.
    impulse_error = 0.
    was_clear = False
    was_loaded = False
    for i, t in enumerate(times):
        for car, state in enumerate(states):
            steer, *_, loads, _ = motion.p3.derivative(
                state, commands[car][0][2*i], 0., 0., details=True)
            data[car, i] = [t, *state[:6], steer, *state[10:14],
                            state[14], state[16], state[18], *loads]

        a, b = [state[:2] + motion.rotate(state[2], pad)
                for state, pad in zip(states, PADS)]
        closure, slip = b - a
        # Require entry through the normal gap. Pads that enter laterally after
        # longitudinal passage cannot retroactively load this fixed world-X pair.
        pad_overlap = abs(slip) <= PAD_WINDOW_M
        eligible = pad_overlap and (was_clear or was_loaded)
        structure_force = 0.
        if eligible and mode != "off":
            structure_force, plastic = series_update(closure, plastic)
        force = structure_force
        if mode == "frozen" and eligible:
            force = FROZEN_STIFFNESS * max(0., closure)
        reference = 0. if mode == "frozen" else plastic.sum()
        was_clear = closure <= reference
        was_loaded = force > 0.

        common_point = (a + b) / 2
        arms = [common_point - state[:2] for state in states]
        shear = 0.
        if force > 0.:
            va, vb = [motion.rotate(state[2], state[3:5]) + state[5] * motion.perp(arm)
                      for state, arm in zip(states, arms)]
            shear_limit = FRICTION * force
            shear = float(np.clip((vb[1] - va[1]) * SHEAR_DAMPING, -shear_limit, shear_limit))
            if i + 1 < len(times):
                work += dt * (force * (vb[0] - va[0]) + shear * (vb[1] - va[1]))

        total = plastic + structure_force / ELASTIC
        plastic_work = np.dot(YIELD, plastic) + .5 * np.dot(HARDENING, plastic**2)
        pulse[i] = [
            t, closure, total.sum(), force, shear, slip,
            total[:3].sum(), total[3:].sum(), plastic[:3].sum(), plastic[3:].sum(),
            *plastic, structure_force, plastic_work, total.sum() - closure,
            .5 * COMPLIANCE * structure_force**2,
        ]
        if i + 1 == len(times):
            break
        impulse = dt * np.array([force, shear])
        if force > 0.:
            before = sum(motion.rotate(state[2], state[3:5]) for state in states)
            for car, state in enumerate(states):
                impulse_step(state, arms[car], (1 - 2 * car) * impulse)
            after = sum(motion.rotate(state[2], state[3:5]) for state in states)
            impulse_error = max(impulse_error, motion.p3.MASS * np.linalg.norm(after - before))
        for car, state in enumerate(states):
            states[car] = motion.integrate(state, *commands[car], 2*i, dt)
    return data, pulse, {"contact_work_j": work, "max_linear_impulse_error_ns": impulse_error}


def save_csv(path, rows, header):
    tmp = path.with_suffix(".csv.tmp")
    np.savetxt(tmp, rows, delimiter=",", comments="", header=header, fmt="%.9f")
    tmp.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def describe(data, pulse, extra):
    cols = PULSE_COLUMNS
    times, closure, shortening, force, shear, slip = pulse[:, :6].T
    active = force > 0.
    loaded = np.flatnonzero(active)
    structure = pulse[:, cols["structure_force"]]
    structural_load = structure > 0.
    released = np.flatnonzero(structural_load)[-1] + 1
    permanent = pulse[:, 8:16]
    pose_vx = np.cos(data[:, :, 3]) * data[:, :, 4] - np.sin(data[:, :, 3]) * data[:, :, 5]
    sampled = active[::int(round(1. / ((times[1] - times[0]) * 120.)))]
    material_work = np.sum((structure[1:] + structure[:-1]) * .5 * np.diff(closure))
    return {
        "first_load_s": times[loaded[0]],
        "last_load_s": times[loaded[-1]],
        "last_structural_load_s": times[released - 1],
        "contact_episodes": int(np.count_nonzero(np.diff(active, prepend=False) & active)),
        "loaded_frames_at_120fps": np.flatnonzero(sampled).tolist(),
        "peak_force_n": force.max(),
        "peak_force_time_s": times[force.argmax()],
        "peak_structural_force_n": structure.max(),
        "peak_shortening_m": shortening.max(),
        "peak_shortening_time_s": times[shortening.argmax()],
        "peak_closure_m": closure.max(),
        "normal_impulse_ns": force[:-1].sum() * times[1],
        "shear_impulse_ns": shear[:-1].sum() * times[1],
        "max_pad_slip_while_loaded_m": abs(slip[active]).max(),
        "residual_a_b_m": permanent[-1, :2].tolist(),
        "residual_parts_m": dict(zip(NAMES, permanent[-1, 2:])),
        "max_plastic_drop_m": max(0., -np.diff(permanent, axis=0).min()),
        "max_unloaded_shape_drift_m": abs(pulse[released:, 2] - shortening[released]).max(),
        "final_rendered_pad_gap_m": pulse[-1, cols["pad_gap"]],
        "final_x_a_b_m": data[:, -1, 1].tolist(),
        "final_y_a_b_m": data[:, -1, 2].tolist(),
        "final_vx_a_b_ms": pose_vx[:, -1].tolist(),
        "peak_abs_pitch_a_b_deg": np.degrees(abs(data[:, :, 12]).max(axis=1)).tolist(),
        "plastic_work_j": pulse[-1, cols["plastic_work_j"]],
        "material_work_minus_plastic_j": material_work - pulse[-1, cols["plastic_work_j"]],
        "max_loaded_compatibility_error_m": abs(shortening[structural_load] - closure[structural_load]).max(),
        **extra,
    }


def assert_export(label, data, curve):
    paths = [HERE / f"{label}{car}.csv" for car in "ab"] + [HERE / f"{label}pulse.csv"]
    with (P4 / "compliance" / "9a.csv").open() as file:
        p4_header = file.readline().strip()
    for path, original, header in zip(paths, [*data, curve], [p4_header, p4_header, PULSE_HEADER]):
        with path.open() as file:
            assert file.readline().strip() == header, path.name
            restored = np.loadtxt(file, delimiter=",")
        assert restored.shape == original.shape and len(restored) == 4801, path.name
        assert np.isfinite(restored).all(), path.name
        assert np.all(np.abs(restored - original) <= 5e-10 + np.spacing(abs(original))), path.name
    return {path.name: digest(path) for path in paths}


def check_clear_paths():
    # P4.4 avoid-1 uses the ordinary stage-4 path. A separate shifted pursuit
    # exercises the transverse gate even when longitudinal pad closure is positive.
    straight = ((0., 0.), (4., 0.))
    offset_drivers = (replace(DRIVERS[0], y=DRIVERS[0].y + 2., steering=straight),
                      replace(DRIVERS[1], steering=straight))
    cases = [("p4_avoid_1", motion.CASES[4]), ("laterally_shifted_pursuit", offset_drivers)]
    # Retain the rejected late-entry test as a scope check. Its full envelopes
    # intersect, so its zero output here cannot be scored as a physical near miss.
    late_entry = (replace(DRIVERS[0], y=DRIVERS[0].y + 2.), DRIVERS[1])
    cases.append(("late_lateral_entry_out_of_scope", late_entry))
    reports = {}
    for name, drivers in cases:
        data, pulse, _ = solve(EXPORT_HZ, "coupled", drivers)
        reference, _, _ = solve(EXPORT_HZ, "off", drivers)
        projected = pulse[:, 1] > 0.
        clearance = min(motion.signed_contact(a[1:4], b[1:4])[0] for a, b in zip(*data))
        reports[name] = {
            "minimum_p4_rigid_envelope_clearance_m": clearance,
            "positive_projected_closure_samples": int(projected.sum()),
            "minimum_pad_lateral_offset_during_projected_closure_m":
                abs(pulse[projected, 5]).min() if projected.any() else None,
            "maximum_contact_force_n": abs(pulse[:, 3:5]).max(),
            "maximum_shortening_or_plastic_m": abs(pulse[:, 6:16]).max(),
            "state_equal_to_contact_off": np.array_equal(data, reference),
        }
    return reports


def compare(ref, fine):
    return {
        "first_load_delta_s": abs(ref["first_load_s"] - fine["first_load_s"]),
        "last_load_delta_s": abs(ref["last_load_s"] - fine["last_load_s"]),
        "peak_force_delta_n": abs(ref["peak_force_n"] - fine["peak_force_n"]),
        "normal_impulse_delta_ns": abs(ref["normal_impulse_ns"] - fine["normal_impulse_ns"]),
        "peak_shortening_delta_m": abs(ref["peak_shortening_m"] - fine["peak_shortening_m"]),
        "max_residual_delta_m": max(abs(a - b) for a, b in
                                    zip(ref["residual_a_b_m"], fine["residual_a_b_m"])),
        "max_final_x_delta_m": max(abs(a - b) for a, b in
                                   zip(ref["final_x_a_b_m"], fine["final_x_a_b_m"])),
    }


def audit(base, export_time):
    started = time.perf_counter()
    p4_csvs = [P4 / "compliance" / f"9{car}.csv" for car in "ab"]
    p4 = np.stack([np.loadtxt(path, delimiter=",", skiprows=1) for path in p4_csvs])
    a11, pulse11, _ = base["11"]
    a12, pulse12, _ = base["12"]
    first_loaded = np.flatnonzero(pulse11[:, 3] > 0.)[0]
    unloaded, unloaded_pulse, _ = solve(EXPORT_HZ, "off")
    close_paths = check_clear_paths()
    clear_cases = [close_paths[name] for name in ("p4_avoid_1", "laterally_shifted_pursuit")]
    late_entry = close_paths["late_lateral_entry_out_of_scope"]
    force_subyield, subyield = series_update(.99 * COMPLIANCE * YIELD.min(), np.zeros(len(NAMES)))
    _, subyield_retained = series_update(0., subyield)
    previous = pulse11[-1, 10:16]
    force_reload, reloaded = series_update(previous.sum() + COMPLIANCE * 50000., previous)
    checks = {
        "equal_initial_motion_and_wheel_phase_through_first_contact": (
            np.array_equal(a11[:, :first_loaded + 1], a12[:, :first_loaded + 1])
            and np.array_equal(a11[:, :first_loaded + 1], unloaded[:, :first_loaded + 1])
            and np.all(
                abs(a11[:, :first_loaded + 1] - p4[:, :first_loaded + 1])
                <= 5e-10 + np.spacing(abs(a11[:, :first_loaded + 1]))
            )
        ),
        "zero_damage_and_force_before_contact": (
            np.count_nonzero(pulse11[:first_loaded, 6:16]) == 0
            and np.count_nonzero(pulse12[:first_loaded, 6:16]) == 0
            and np.count_nonzero(pulse11[:first_loaded, 3:5]) == 0
            and np.count_nonzero(pulse12[:first_loaded, 3:5]) == 0
        ),
        "zero_damage_and_force_when_contact_disabled": (
            not np.any(unloaded_pulse[:, 6:16]) and not np.any(unloaded_pulse[:, 3:5])
        ),
        "subyield_load_recovers_fully": (
            0. < force_subyield < YIELD.min() and not subyield.any() and not subyield_retained.any()
        ),
        "subyield_reload_preserves_old_damage": (
            abs(force_reload - 50000.) < 1e-9 and np.array_equal(previous, reloaded)
        ),
        "both_near_misses_clear_and_undamaged": all(
            item["minimum_p4_rigid_envelope_clearance_m"] > 0.
            and item["maximum_contact_force_n"] == 0.
            and item["maximum_shortening_or_plastic_m"] == 0.
            and item["state_equal_to_contact_off"]
            for item in clear_cases
        ),
        "transverse_gate_exercised_during_positive_projected_closure": (
            close_paths["laterally_shifted_pursuit"]["positive_projected_closure_samples"] > 0
            and close_paths["laterally_shifted_pursuit"]
                ["minimum_pad_lateral_offset_during_projected_closure_m"] > PAD_WINDOW_M
        ),
        "late_lateral_entry_does_not_trigger_rear_pad_law": (
            late_entry["minimum_p4_rigid_envelope_clearance_m"] < 0.
            and late_entry["minimum_pad_lateral_offset_during_projected_closure_m"] < PAD_WINDOW_M
            and late_entry["maximum_contact_force_n"] == 0.
            and late_entry["maximum_shortening_or_plastic_m"] == 0.
        ),
    }
    runs, deltas, hashes = {}, {}, {}
    for label, mode in (("11", "coupled"), ("12", "frozen")):
        runs[label] = {str(EXPORT_HZ): describe(*base[label])}
        hashes.update(assert_export(label, *base[label][:2]))
        for hz in (2400, 4800):
            runs[label][str(hz)] = describe(*solve(hz, mode))
        deltas[label] = {}
        for low, high in ((1200, 2400), (2400, 4800)):
            delta = compare(runs[label][str(low)], runs[label][str(high)])
            deltas[label][f"{low}_to_{high}"] = delta
            checks[f"{label}_converges_{low}_to_{high}"] = (
                delta["first_load_delta_s"] <= 1. / low
                and delta["last_load_delta_s"] <= 1. / low
                and delta["peak_force_delta_n"] < .01 * runs[label][str(high)]["peak_force_n"]
                and delta["normal_impulse_delta_ns"] < 15.
                and delta["peak_shortening_delta_m"] < .001
                and delta["max_residual_delta_m"] < .001
                and delta["max_final_x_delta_m"] < .02
            )
        for hz, stats in runs[label].items():
            checks[f"{label}_{hz}_unloads_once_and_keeps_residual"] = (
                stats["contact_episodes"] == 1
                and stats["max_plastic_drop_m"] == 0.
                and stats["max_unloaded_shape_drift_m"] == 0.
                and stats["final_rendered_pad_gap_m"] > 2.
                and stats["max_loaded_compatibility_error_m"] < 1e-12
                and stats["max_linear_impulse_error_ns"] < 1e-8
                and abs(stats["material_work_minus_plastic_j"]) < 15.
            )
    checks["frozen_feedback_changes_impulse_and_trajectory"] = (
        abs(runs["11"]["1200"]["normal_impulse_ns"] - runs["12"]["1200"]["normal_impulse_ns"]) > 100.
        and min(abs(a11[:, -1, 1] - a12[:, -1, 1])) > .10
    )
    inputs = (P4_PULSE, EVENTS, P4 / "impact" / "generate.py", P4 / "motion" / "generate.py",
              P4.parent / "2026-12-28-vector" / "motion" / "generate.py", *p4_csvs)
    summary = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "frozen_stiffness_n_m": FROZEN_STIFFNESS,
        "runs": runs,
        "convergence": deltas,
        "no_damage_controls": close_paths,
        "pre_contact_equal_samples_including_first_positive_force": int(first_loaded + 1),
        "checks": {key: bool(value) for key, value in checks.items()},
        "tracked_input_sha256": {str(path.relative_to(P4.parent)): digest(path) for path in inputs},
        "output_sha256": hashes,
        "export_elapsed_s": export_time,
        "audit_elapsed_s": time.perf_counter() - started,
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    failures = [key for key, value in checks.items() if not value]
    if failures:
        raise RuntimeError(f"Audit failed: {', '.join(failures)}")
    print(f"Audit passed {len(checks)} checks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-only", action="store_true", help="skip additional audit runs")
    args = parser.parse_args()
    started = time.perf_counter()
    base = {}
    for label, mode in (("11", "coupled"), ("12", "frozen")):
        data, pulse, extra = base[label] = solve(EXPORT_HZ, mode)
        for car, rows in zip("ab", data):
            save_csv(HERE / f"{label}{car}.csv", rows, motion.p3.HEADER)
        save_csv(HERE / f"{label}pulse.csv", pulse, PULSE_HEADER)
        print(f"{label} {mode}: {len(pulse)} samples, "
              f"peak force {pulse[:, 3].max():.1f} N, residual {pulse[-1, 2]:.6f} m",
              flush=True)
    if not args.export_only:
        audit(base, time.perf_counter() - started)


if __name__ == "__main__":
    main()
