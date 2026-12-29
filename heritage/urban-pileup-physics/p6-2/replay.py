#!/usr/bin/env python3
"""Solve P6 load-path variants on the P5 contact-11 initial conditions."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
P5 = HERE.parents[1] / "2026-12-28-crush" / "contact"
sys.dont_write_bytecode = True
sys.path.insert(0, str(P5))
import crush as p5  # noqa: E402

motion = p5.motion
EXPORT_HZ = p5.EXPORT_HZ
STRUCTURE_HEADER = "t,near,far,beam,clip,force,work"
# For branch elements, normal force = axial force * cosine; virtual work
# requires the normal-equivalent displacement to be axial shortening / cosine.
COSINE = np.array([1., 1., 1., 1., 1., 1., .70, 1., 1.])
STIFFNESS = 1e6 * np.array([18., 15., 19., 15., 12., 17., .55, 7., 10.]) * COSINE**2
YIELD = 1e3 * np.array([45., 54., 75., 33., 38., 59., 9., 9., 10.4]) * COSINE
HARDENING = 1e6 * np.array([2.3, 1.15, 2.15, 1.8, .90, 1.95, .30, .85, 1.2]) * COSINE**2
CLIP_OPENING_RATIO = .24
CLIP_LIMITS_M = np.array([.008, .012, .018, .024])
CASES = ("18", "coupled"), ("19", "fixed")
SUFFIXES = ("a", "b", "pulse", "structure")


class Series:
    """Exact axial return mapping in normal-equivalent coordinates."""

    def __init__(self, start, end, plastic):
        self.parts = slice(start, end)
        self.compliance = 1. / STIFFNESS[self.parts]
        self.hardening = HARDENING[self.parts]
        self.yield_force = YIELD[self.parts]
        self.old = plastic[self.parts]
        thresholds = self.yield_force + self.hardening * self.old
        ordered = np.argsort(thresholds)
        self.force_knots = np.r_[0., thresholds[ordered]]
        slope = np.r_[self.compliance.sum(),
                      self.compliance.sum() + np.cumsum(1. / self.hardening[ordered])]
        self.stroke_knots = np.r_[self.old.sum(),
                                  self.old.sum() + np.cumsum(slope[:-1] * np.diff(self.force_knots))]
        self.slopes = slope
        self.zero = self.stroke_knots[0]

    def force(self, stroke):
        if stroke <= self.zero:
            return 0.
        index = np.searchsorted(self.stroke_knots, stroke, side="right") - 1
        return self.force_knots[index] + (stroke - self.stroke_knots[index]) / self.slopes[index]

    def stroke(self, force):
        index = np.searchsorted(self.force_knots, force, side="right") - 1
        return self.stroke_knots[index] + (force - self.force_knots[index]) * self.slopes[index]

    def state(self, force):
        plastic = np.maximum(self.old, (force - self.yield_force) / self.hardening)
        return plastic, plastic + self.compliance * force


def load_paths(closure, old):
    """A rear in series with two copper paths sharing one front node."""
    zero = old[:3].sum() + min(old[3:6].sum(), old[6:].sum())
    if closure <= zero:
        return np.zeros(3), old, old
    rear, near, far = (Series(part, part + 3, old) for part in (0, 3, 6))
    # At each copper knot F = F_near + F_far. A rear adds its series
    # displacement. Also insert any rear yield inside a copper segment.
    node_knots = np.unique(np.r_[near.stroke_knots, far.stroke_knots])
    front_forces = np.array([near.force(x) + far.force(x) for x in node_knots])
    final_slope = 1. / near.slopes[-1] + 1. / far.slopes[-1]
    rear_nodes = np.interp(rear.force_knots, front_forces, node_knots)
    beyond = rear.force_knots > front_forces[-1]
    rear_nodes[beyond] = node_knots[-1] + (rear.force_knots[beyond] - front_forces[-1]) / final_slope
    knots = np.unique(np.r_[node_knots, rear_nodes])
    closures = np.array([x + rear.stroke(near.force(x) + far.force(x)) for x in knots])
    if closure <= closures[-1]:
        node = np.interp(closure, closures, knots)
    else:
        combined_slope = 1. + rear.slopes[-1] * final_slope
        node = knots[-1] + (closure - closures[-1]) / combined_slope
    near_force = near.force(node)
    far_force = far.force(node)
    forces = np.array([near_force + far_force, near_force, far_force])
    states = [branch.state(force) for branch, force in zip((rear, near, far), forces)]
    plastic, total = (np.concatenate(parts) for parts in zip(*states))
    return forces, plastic, total



def solve(hz, mode, drivers=p5.DRIVERS):
    dt = 1. / hz
    times = np.arange(p5.DURATION * hz + 1) * dt
    step_times = np.arange(2 * len(times) - 1) * dt / 2
    commands = [motion.prepare_commands(driver, step_times) for driver in drivers]
    states = [motion.initialize(driver) for driver in drivers]
    data = np.empty((2, len(times), 19))
    pulse = np.empty((len(times), len(p5.PULSE_COLUMNS)))
    structure = np.empty((len(times), len(STRUCTURE_HEADER.split(","))))
    diagnostics = np.zeros((len(times), 4))
    plastic = np.zeros(len(STIFFNESS))
    was_clear = was_engaged = False
    clips = 0
    impulse_error = 0.
    for i, t in enumerate(times):
        for car, state in enumerate(states):
            steer, *_, loads, _ = motion.p3.derivative(
                state, commands[car][0][2*i], 0., 0., details=True)
            data[car, i] = [t, *state[:6], steer, *state[10:14],
                            state[14], state[16], state[18], *loads]
        a, b = [state[:2] + motion.rotate(state[2], pad)
                for state, pad in zip(states, p5.PADS)]
        closure, slip = b - a
        eligible = abs(slip) <= p5.PAD_WINDOW_M and (was_clear or was_engaged)
        forces, total = np.zeros(3), plastic
        if eligible and mode != "off":
            forces, plastic, total = load_paths(closure, plastic)
        structure_force, near_force, far_force = forces
        a_permanent = plastic[:3].sum()
        b_permanent = plastic[3:6].sum()
        reference = a_permanent + min(b_permanent, plastic[6:].sum())
        # The fixed control keeps the live local damage offset and the model's
        # eligibility gate. Only the feedback law at the hit face changes.
        force = structure_force
        if mode == "fixed" and eligible:
            force = p5.FROZEN_STIFFNESS * max(0., closure - a_permanent - b_permanent)
        was_clear = closure <= reference
        was_engaged = structure_force > 0.

        arms = [(a + b) / 2 - state[:2] for state in states]
        shear = 0.
        if force > 0.:
            va, vb = [motion.rotate(state[2], state[3:5]) + state[5] * motion.perp(arm)
                      for state, arm in zip(states, arms)]
            limit = p5.FRICTION * force
            shear = float(np.clip((vb[1] - va[1]) * p5.SHEAR_DAMPING, -limit, limit))
        near_stroke, far_stroke = total[4:6].sum(), total[7:9].sum()
        pull = CLIP_OPENING_RATIO * max(0., near_stroke - far_stroke)
        if structure_force > 0.:
            clips = max(clips, np.count_nonzero(pull >= CLIP_LIMITS_M))
        plastic_work = YIELD @ plastic + .5 * (HARDENING @ plastic**2)
        elastic_energy = .5 * (STIFFNESS @ (total - plastic)**2)
        a_total, b_total = total[:3].sum(), total[3:6].sum()
        shortening = a_total + b_total
        pulse[i] = [t, closure, shortening, force, shear, slip, a_total, b_total,
                    a_permanent, b_permanent, *plastic[:6], structure_force,
                    plastic_work, shortening - closure, elastic_energy]
        structure[i] = [t, near_stroke, far_stroke, total[6] * COSINE[6],
                        clips / len(CLIP_LIMITS_M), force, plastic_work]
        far_total = total[6:].sum()
        active_node = b_total if near_force > 0. else far_total
        common_node_error = b_total - far_total if near_force > 0. and far_force > 0. else 0.
        diagnostics[i] = [near_force, far_force, a_total + active_node - closure, common_node_error]
        if i + 1 == len(times):
            break
        if force > 0.:
            impulse = dt * np.array([force, shear])
            before = sum(motion.rotate(state[2], state[3:5]) for state in states)
            for car, state in enumerate(states):
                p5.impulse_step(state, arms[car], (1 - 2 * car) * impulse)
            after = sum(motion.rotate(state[2], state[3:5]) for state in states)
            impulse_error = max(impulse_error, motion.p3.MASS * np.linalg.norm(after - before))
        states = [motion.integrate(state, *command, 2*i, dt)
                  for state, command in zip(states, commands)]
    return data, pulse, structure, diagnostics, impulse_error, plastic


def read_reference(suffix):
    with (P5 / f"11{suffix}.csv").open() as file:
        return file.readline().strip(), np.loadtxt(file, delimiter=",")


def summarize(run):
    data, pulse, structure, diagnostics, error, permanent = run
    loaded = pulse[:, 3] > 0.
    structural = pulse[:, 16] > 0.
    release_index = np.flatnonzero(structural)[-1] + 1
    summary = p5.describe(data, pulse, {})
    # P5 treated the visible pad as its only load path. Assess the actual
    # active node here, including compression carried after the near path opens.
    del summary["max_loaded_compatibility_error_m"]
    transition = np.flatnonzero(np.diff(structure[:, 4], prepend=0.) > 0.)
    summary.update({
        "max_network_closure_error_m": abs(diagnostics[structural, 2]).max(),
        "max_parallel_node_error_m": abs(diagnostics[:, 3]).max(),
        "max_force_balance_error_n": abs(pulse[:, 16] - diagnostics[:, :2].sum(axis=1)).max(),
        "peak_branch_force_n": diagnostics[:, :2].max(axis=0).tolist(),
        "far_branch_share_at_peak_structure_force":
            diagnostics[pulse[:, 16].argmax(), 1] / pulse[:, 16].max(),
        "far_only_structure_samples": int(np.count_nonzero(
            (diagnostics[:, 0] == 0.) & (diagnostics[:, 1] > 0.))),
        "max_linear_impulse_error_ns": error,
        "peak_near_far_beam_m": structure[:, 1:4].max(axis=0).tolist(),
        "residual_near_far_beam_m": structure[-1, 1:4].tolist(),
        "residual_far_diagonal_box_rail_axial_m": (permanent[6:] * COSINE[6:]).tolist(),
        "clip_transitions_s_and_fraction": structure[transition][:, [0, 4]].tolist(),
        "final_clip_fraction": structure[-1, 4],
        "max_unloaded_structure_drift": abs(structure[release_index:, 1:5]
                                            - structure[release_index:, 1:5][0]).max(),
        "final_yaw_deg": np.degrees(data[:, -1, 3]).tolist(),
        "max_abs_yaw_deg": np.degrees(abs(data[:, :, 3]).max(axis=1)).tolist(),
        "minimum_gap_after_network_unloads_m": pulse[release_index:, 18].min(),
        "last_positive_feedback_sample": int(np.flatnonzero(loaded)[-1]),
    })
    return summary


def audit(references, base, export_elapsed):
    started = time.perf_counter()
    checks, hashes, results = {}, {}, {}
    ref_data = np.stack([rows for _, rows in references[:2]])
    ref_pulse = references[2][1]
    first = np.flatnonzero(ref_pulse[:, 3] > 0.)[0]
    ref_yaw = np.degrees(ref_data[:, -1, 3])
    for label, mode in CASES:
        data, pulse, structure, *_ = base[label]
        for suffix, expected, original in zip(
            SUFFIXES, [*(head for head, _ in references), STRUCTURE_HEADER],
            [*data, pulse, structure],
        ):
            path = HERE / f"{label}{suffix}.csv"
            with path.open() as file:
                header = file.readline().strip()
                rows = np.loadtxt(file, delimiter=",")
            hashes[path.name] = p5.digest(path)
            checks[f"{path.stem}_format_and_roundtrip"] = bool(
                header == expected and rows.shape == original.shape
                and np.array_equal(rows[:, 0], ref_pulse[:, 0])
                and np.isfinite(rows).all()
                and np.all(abs(rows - original) <= 5e-10 + np.spacing(abs(original))))
        stats = summarize(base[label])
        fine = summarize(solve(2400, mode))
        deltas = p5.compare(stats, fine)
        results[label] = {"1200": stats, "2400": fine, "resolution_deltas": deltas}
        checks[f"{label}_same_preimpact_motion_and_zero_damage"] = bool(
            np.allclose(data[:, :first + 1], ref_data[:, :first + 1], rtol=0., atol=5.1e-10)
            and not structure[:first, 1:].any() and not pulse[:first, 2:5].any())
        checks[f"{label}_unloads_once_and_stays_close_to_p5_yaw"] = bool(
            stats["contact_episodes"] == 1 and stats["minimum_gap_after_network_unloads_m"] > 0.
            and stats["final_rendered_pad_gap_m"] > 2.
            and abs(np.asarray(stats["final_yaw_deg"]) - ref_yaw).max() < 2.
            and abs(data[:, -1, 2] - ref_data[:, -1, 2]).max() < .60)
        checks[f"{label}_two_paths_balance_force_and_work"] = bool(
            min(stats["peak_branch_force_n"]) > 3000.
            and stats["far_branch_share_at_peak_structure_force"] > .05
            and min(stats["residual_far_diagonal_box_rail_axial_m"]) > 0.
            and stats["max_network_closure_error_m"] < 1e-12
            and stats["max_parallel_node_error_m"] < 1e-12
            and stats["max_force_balance_error_n"] < 1e-8
            and stats["max_linear_impulse_error_ns"] < 1e-8
            and abs(stats["material_work_minus_plastic_j"]) < 10.)
        checks[f"{label}_permanent_clip_and_structure"] = bool(
            np.all(np.diff(structure[:, 4], axis=0) >= 0.)
            and np.all((structure[:, 4] >= 0.) & (structure[:, 4] <= 1.))
            and np.all(np.diff(structure[:, 6]) >= 0.)
            and stats["max_plastic_drop_m"] == 0. and stats["max_unloaded_structure_drift"] == 0.
            and 0. < stats["final_clip_fraction"] < 1.)
        checks[f"{label}_half_step_convergence"] = bool(
            deltas["normal_impulse_delta_ns"] < 15. and deltas["max_residual_delta_m"] < .001
            and deltas["max_final_x_delta_m"] < .025
            and abs(np.asarray(stats["residual_near_far_beam_m"])
                    - fine["residual_near_far_beam_m"]).max() < .001
            and stats["final_clip_fraction"] == fine["final_clip_fraction"])
    straight = ((0., 0.), (4., 0.))
    near_miss_drivers = (replace(p5.DRIVERS[0], y=p5.DRIVERS[0].y + 2., steering=straight),
                         replace(p5.DRIVERS[1], steering=straight))
    miss = solve(EXPORT_HZ, "coupled", near_miss_drivers)
    off = solve(EXPORT_HZ, "off", near_miss_drivers)
    clearance = min(motion.signed_contact(a[1:4], b[1:4])[0] for a, b in zip(*miss[0]))
    checks["near_miss_no_force_no_clip_no_deformation"] = bool(
        miss[1][:, 1].max() > 0. and clearance > 0.
        and np.array_equal(miss[0], off[0]) and not miss[2][:, 1:].any())
    zero = np.zeros(len(STIFFNESS))
    force_subyield, _, fine_total = load_paths(.001, zero)
    force_unloaded, plastic_unloaded, total_unloaded = load_paths(0., zero)
    checks["subyield_load_and_unload_without_permanent_damage"] = bool(
        force_subyield[0] > 0. and fine_total.max() > 0.
        and not force_unloaded.any() and not plastic_unloaded.any() and not total_unloaded.any()
        and not load_paths(.001, zero)[1].any())
    impulse_change = abs(results["18"]["1200"]["normal_impulse_ns"]
                         - results["19"]["1200"]["normal_impulse_ns"])
    checks["control_changes_force_and_motion"] = bool(
        impulse_change > 100. and abs(base["18"][0][:, -1, 1:3]
                                      - base["19"][0][:, -1, 1:3]).max() > .10)
    inputs = [P5 / name for name in ("crush.py", "11a.csv", "11b.csv", "11pulse.csv")]
    inputs.extend((p5.EVENTS, p5.P4 / "impact" / "generate.py", p5.P4 / "motion" / "generate.py",
                   p5.P4.parent / "2026-12-28-vector" / "motion" / "generate.py", Path(__file__).resolve()))
    report = {
        "python": platform.python_version(), "numpy": np.__version__,
        "fixed_stiffness_n_m": p5.FROZEN_STIFFNESS,
        "p5_final_yaw_deg": ref_yaw.tolist(), "p5_final_y_m": ref_data[:, -1, 2].tolist(),
        "p5_final_normal_impulse_ns": float(ref_pulse[:, 3].sum() / EXPORT_HZ),
        "near_miss_minimum_rigid_clearance_m": clearance,
        "normal_impulse_change_ns": impulse_change,
        "export_elapsed_s": export_elapsed, "audit_elapsed_s": time.perf_counter() - started,
        "runs": results, "checks": checks, "output_sha256": hashes,
        "input_sha256": {str(path.relative_to(HERE.parents[1])): p5.digest(path) for path in inputs},
    }
    (HERE / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    failures = [name for name, passed in checks.items() if not passed]
    if failures:
        raise RuntimeError(f"Audit failed: {', '.join(failures)}")
    print(f"Audit passed {len(checks)} checks in {report['audit_elapsed_s']:.2f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-only", action="store_true", help="write eight CSV files without extra runs")
    args = parser.parse_args()
    started = time.perf_counter()
    references = [read_reference(suffix) for suffix in SUFFIXES[:3]]
    base = {}
    for label, mode in CASES:
        run = base[label] = solve(EXPORT_HZ, mode)
        data, pulse, structure, *_ = run
        for suffix, header, rows in zip(
            SUFFIXES, [*(head for head, _ in references), STRUCTURE_HEADER], [*data, pulse, structure],
        ):
            p5.save_csv(HERE / f"{label}{suffix}.csv", rows, header)
        info = summarize(run)
        print(f"{label} {mode}: {len(pulse)} samples, "
              f"{info['normal_impulse_ns']:.1f} N·s, "
              f"{info['final_rendered_pad_gap_m']:.3f} m final pad gap", flush=True)
    elapsed = time.perf_counter() - started
    print(f"Export finished in {elapsed:.2f} s", flush=True)
    if not args.export_only:
        audit(references, base, elapsed)


if __name__ == "__main__":
    main()
