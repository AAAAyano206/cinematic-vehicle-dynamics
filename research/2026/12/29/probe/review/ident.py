"""Reproduce the sigma seating-state observability check using the released plant."""

from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
EVENTS = Path(__file__).resolve().parents[2] / "2026-12-29-events"
CLOCKS = (4800, 9600)
MATERIALS = ((0.9, 0.9), (1.0, 1.0), (1.1, 1.1))
LEVELS = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8)
EXCITATIONS = (0.03, 0.25, 0.55)
PAIR_INDICES = tuple(combinations(range(len(LEVELS)), 2))
TIMING_COLUMNS = (1, 2, 4)
TIME_TOLERANCE_MS = 1.0
FORCE_TOLERANCE_N = 10.0
FORCE_WINDOW_MS = 10


def load_source(name, relative_path):
    spec = spec_from_file_location(name, EVENTS / relative_path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_sigma(update, inputs, initial_state, hz):
    """Use the released force law, changing only the initialization of seating."""
    steps = 8 * hz // 25
    dt = 1.0 / hz
    q = np.zeros((len(inputs), steps + 1))
    v = np.empty_like(q)
    f = np.empty((len(inputs), steps))
    v[:, 0] = 10.0 * inputs[:, 2]
    z = initial_state.copy()
    spring_factor, damper_factor = inputs[:, :2].T
    for step in range(steps):
        f[:, step], z, acceleration = update(
            q[:, step], v[:, step], z, spring_factor, damper_factor, dt
        )
        v[:, step + 1] = v[:, step] + dt * acceleration
        q[:, step + 1] = q[:, step] + dt * v[:, step + 1]
    return {"q": q, "v": v, "f": f}, z


def comparable_time_gap(left, right):
    missing_left = np.isnan(left)
    missing_right = np.isnan(right)
    if not np.array_equal(missing_left, missing_right):
        return np.inf
    return float(np.abs(left[~missing_left] - right[~missing_right]).max(initial=0.0))


@dataclass(frozen=True)
class Pair:
    group: int
    left: int
    right: int
    time_gap_ms: float
    force_gap_n: float
    identical_trace: bool


def compare(traces, timings, hz):
    force_steps = FORCE_WINDOW_MS * hz // 1000
    pairs = []
    for group in range(len(MATERIALS)):
        for left, right in PAIR_INDICES:
            first, second = (group * len(LEVELS) + i for i in (left, right))
            pairs.append(Pair(
                group,
                left,
                right,
                comparable_time_gap(timings[first], timings[second]),
                float(np.abs(traces["f"][first, :force_steps] - traces["f"][second, :force_steps]).max()),
                all(np.array_equal(values[first], values[second]) for values in traces.values()),
            ))
    return pairs


def summarize(hz, excitation, timings, pairs):
    exact = sum(pair.time_gap_ms == 0.0 for pair in pairs)
    within_time = sum(pair.time_gap_ms <= TIME_TOLERANCE_MS for pair in pairs)
    within_force = sum(pair.force_gap_n <= FORCE_TOLERANCE_N for pair in pairs)
    identical = sum(pair.identical_trace for pair in pairs)
    finite_force = [pair.force_gap_n for pair in pairs]
    recontacts = np.isfinite(timings[:, 2]).sum()
    print(
        f"{hz:4d} {excitation:.2f} {recontacts:2d}/{len(timings)} "
        f"{exact:2d}/{len(pairs)} {within_time:2d}/{len(pairs)} "
        f"{within_force:2d}/{len(pairs)} {identical:2d}/{len(pairs)} "
        f"{min(finite_force):8.4f} {max(finite_force):8.4f}"
    )


def main():
    plant = load_source("released_plant", "latent/holdout/plant.py")
    observe = load_source("released_event", "code/event.py").observe
    material_grid = np.repeat(MATERIALS, len(LEVELS), axis=0)
    initial_state = np.tile(LEVELS, len(MATERIALS))
    cold = initial_state == 0.0
    both_clocks = {}
    canonical_checks = 0
    print("hz exc recontact exact_time within_1ms within_10N identical_qvf min_early_N max_early_N")
    for hz in CLOCKS:
        for excitation in EXCITATIONS:
            inputs = np.column_stack((material_grid, np.full(len(initial_state), excitation)))
            traces, final_state = run_sigma(plant._clearance, inputs, initial_state, hz)
            canonical = plant.trace("sigma", inputs[cold], hz)
            for channel, values in traces.items():
                np.testing.assert_array_equal(values[cold], canonical[channel])
            canonical_checks += int(cold.sum())
            timings = observe(traces, hz)[:, TIMING_COLUMNS]
            pairs = compare(traces, timings, hz)
            both_clocks[hz, excitation] = pairs
            summarize(hz, excitation, timings, pairs)

            # At nominal material, retain one fixed pair across all excitations.
            pair = next(pair for pair in pairs if (pair.group, pair.left, pair.right) == (1, 1, 5))
            rows = len(LEVELS) + np.array([pair.left, pair.right])
            print(
                "    z0=0.20/0.80, nominal material:",
                "t_ms=", np.round(timings[rows], 6).tolist(),
                "z_end=", np.round(final_state[rows], 6).tolist(),
                "max_q_mm=", np.round(traces["q"][rows].max(axis=1) * 1000, 6).tolist(),
                f"early_force_gap_N={pair.force_gap_n:.6f}",
            )

            if excitation == EXCITATIONS[0]:
                previously_seated = initial_state >= LEVELS[1]
                np.testing.assert_array_equal(final_state[previously_seated], initial_state[previously_seated])
                maximum_depth_mm = traces["q"][previously_seated].max() * 1000
                print(f"    already seated max q across all three materials: {maximum_depth_mm:.6f} mm")

    print("both clocks required: exc exact_time within_1ms within_10N identical_qvf")
    for excitation in EXCITATIONS:
        a, b = (both_clocks[hz, excitation] for hz in CLOCKS)
        joined = tuple(zip(a, b, strict=True))
        counts = (
            sum(max(x.time_gap_ms, y.time_gap_ms) == 0.0 for x, y in joined),
            sum(max(x.time_gap_ms, y.time_gap_ms) <= TIME_TOLERANCE_MS for x, y in joined),
            sum(max(x.force_gap_n, y.force_gap_n) <= FORCE_TOLERANCE_N for x, y in joined),
            sum(x.identical_trace and y.identical_trace for x, y in joined),
        )
        print(f"    {excitation:.2f}", *(f"{count}/{len(joined)}" for count in counts))
    print(f"canonical z0=0 equality: {canonical_checks}/{canonical_checks} trajectories")


if __name__ == "__main__":
    main()
