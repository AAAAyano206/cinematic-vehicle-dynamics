"""Compare two 36-input stability checks on the first released psi deployment."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
import ctypes
import json
import subprocess
import sys
import tempfile

import numpy as np


sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
RIVAL = ROOT / "research/2026-12-29-rival"
EVENTS = ROOT / "research/2026-12-29-events"
sys.path[:0] = [str(RIVAL), str(EVENTS / "code"), str(RIVAL / "holdout")]

import runtime
from plant import trace


HZ = 4800
MATERIAL = (0.68, 1.0, 1.32)
CORNER_EXCITATION = (0.10, 0.33, 0.65, 0.97)
LOW_EXCITATION = (0.03, 0.05, 0.07, 0.09)
CHANNELS = ("q", "v", "f")


def restore(term):
    if isinstance(term, int):
        return term
    op, left, right, constant = term
    return op, restore(left), restore(right), constant


def load_public_deployment():
    results = RIVAL / "results"
    raw = (results / "predictions.json").read_bytes()
    lock = json.loads((results / "lock.json").read_text())
    seal = (RIVAL / "seal.json").read_bytes()
    archive = json.loads(raw)
    archived = archive["rows"][1]
    if sha256(raw).hexdigest() != lock["predictions"] or sha256(seal).hexdigest() != lock["source"]:
        raise ValueError("The released prediction or source archive does not match its lock")
    manifest = json.loads(seal)
    for relative in ("runner.cpp", "runtime.py", "state.py", "holdout/plant.py"):
        source = RIVAL / relative
        if sha256(source.read_bytes()).hexdigest() != manifest[str(source.relative_to(ROOT))]:
            raise ValueError(f"The released source differs from its seal: {relative}")
    if archived["task"] != "psi" or archived["log"]["first"]["decision"] != 0:
        raise ValueError("Unexpected deployed first-batch psi expression")
    program = archived["log"]["first"]["guarded"]
    if runtime.digest(program) != archived["models"]["first"]["expression"]:
        raise ValueError("The archived first-generation expression does not match its digest")
    for phase in program:
        phase["terms"] = [restore(term) for term in phase["terms"]]
    # The roots are already disclosed in this release. Use them only for the
    # positive-control replay, after the two search grids are fixed.
    seed = np.random.SeedSequence(archive["seeds"][0]).spawn(2)[1]
    support, pool, query = runtime.inputs(seed)
    coordinates = runtime.digest([np.vstack([support, pool[:24]]).tolist(), query.tolist()])
    if coordinates != archived["coordinates"]:
        raise ValueError("The archived positive-control coordinates did not replay")
    return program, query, archived["models"]["first"]


def instrumented_runner(binary):
    source = (RIVAL / "runner.cpp").read_text()
    signature = "double *force, int *counts){"
    threshold = "if(std::abs(acc)>1e5 || f>1e6)clipped=true;"
    if source.count(signature) != 1 or source.count(threshold) != 1:
        raise ValueError("The public interpreter no longer matches the audit instrumentation")
    source = source.replace(
        signature,
        "double *force, int *counts, int *first, double *raw_acc, double *raw_force){",
    ).replace(threshold, """if (std::abs(acc)>1e5 || f>1e6) {
    if (!clipped) { first[i]=k; raw_acc[i]=acc; raw_force[i]=f; }
    clipped=true;
   }""")
    subprocess.run(
        ["c++", "-std=c++17", "-ffp-contract=off", "-O3", "-fPIC", "-shared",
         "-x", "c++", "-", "-o", str(binary)],
        input=source, text=True, check=True,
    )
    library = ctypes.CDLL(str(binary))
    library.integrate.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 10
    library.integrate.restype = ctypes.c_int
    return library


@dataclass(frozen=True)
class Scan:
    inputs: np.ndarray
    model: dict
    reference: dict
    first_clip: np.ndarray
    acceleration: np.ndarray
    force: np.ndarray


def measure(program, inputs, monitor):
    inputs = np.ascontiguousarray(inputs, dtype=np.float64)
    reference = trace("psi", inputs, HZ)
    model, expected_bad, expected_counts = runtime.rollout(program, inputs)
    table, sizes = runtime.pack(program)
    replay = {name: np.empty_like(model[name]) for name in CHANNELS}
    counts = np.zeros((len(inputs), 4), dtype=np.int32)
    steps = np.full(len(inputs), -1, dtype=np.int32)
    acceleration = np.full(len(inputs), np.nan)
    force = np.full(len(inputs), np.nan)
    arrays = (inputs, table, sizes, *replay.values(), counts, steps, acceleration, force)
    bad = monitor.integrate(len(inputs), *(array.ctypes.data for array in arrays))
    if not (bad == expected_bad == np.count_nonzero(steps >= 0)):
        raise ValueError("Recorded threshold hits differ from the canonical interpreter")
    np.testing.assert_array_equal(counts.sum(axis=0), expected_counts)
    for name in CHANNELS:
        np.testing.assert_array_equal(replay[name], model[name])
    return Scan(inputs, model, reference, steps, acceleration, force)


def report_hit(scan, row):
    step = int(scan.first_clip[row])
    q = scan.model["q"][row]
    v = scan.model["v"][row]
    opening = np.flatnonzero((q[:step + 1] <= 0) & (v[:step + 1] < 0))
    first_outward = f"{opening[0] * 1000 / HZ:.6f}" if opening.size else "none"
    a, f = scan.acceleration[row], scan.force[row]
    trigger = "+".join(name for name, crossed in (("acceleration", abs(a) > 1e5), ("force", f > 1e6)) if crossed)
    print(
        f"  row {row:3d} x=[{' '.join(f'{value:.10f}' for value in scan.inputs[row])}] "
        f"first_outward_ms={first_outward} first_clip_step={step} t_ms={step * 1000 / HZ:.6f} "
        f"trigger={trigger} q_m={q[step]:.6f} v_m_s={v[step]:.6f} "
        f"raw_a_m_s2={a:.6f} raw_f_N={f:.6f} "
        f"peak_abs_q_m={np.max(np.abs(q)):.6f} "
        f"reference_peak_abs_q_m={np.max(np.abs(scan.reference['q'][row])):.6f}"
    )


def report_grid(label, scan):
    clipped = np.flatnonzero(scan.first_clip >= 0)
    print(f"{label}: {len(clipped)}/{len(scan.inputs)} clipped")
    print(
        f"  max_abs_q_m model/reference={np.max(np.abs(scan.model['q'])):.6f}/"
        f"{np.max(np.abs(scan.reference['q'])):.6f}; max_abs_v_m_s model/reference="
        f"{np.max(np.abs(scan.model['v'])):.6f}/{np.max(np.abs(scan.reference['v'])):.6f}"
    )
    for level in sorted(set(scan.inputs[:, 2])):
        rows = scan.inputs[:, 2] == level
        print(f"  excitation {level:.2f}: {np.count_nonzero(scan.first_clip[rows] >= 0)}/{np.count_nonzero(rows)} clipped")
    for row in clipped:
        report_hit(scan, int(row))


def main():
    corner = list(product(MATERIAL, MATERIAL, CORNER_EXCITATION))
    low = list(product(MATERIAL, MATERIAL, LOW_EXCITATION))
    assert len(set(corner)) == len(set(low)) == 36
    assert set(corner).isdisjoint(low)
    program, old_query, archived = load_public_deployment()
    scratch = ROOT / ".runtime/counter"
    with tempfile.TemporaryDirectory(prefix="psi-search-", dir=scratch if scratch.is_dir() else None) as temporary:
        canonical = Path(temporary) / "canonical.so"
        runtime.build(canonical)
        runtime.load(canonical)
        monitor = instrumented_runner(Path(temporary) / "monitor.so")
        report_grid("fixed corners", measure(program, corner, monitor))
        report_grid("low excitation", measure(program, low, monitor))

        old = measure(program, old_query, monitor)
        trajectory_bytes = b"".join(old.model[name].astype("<f8").tobytes() for name in CHANNELS)
        if sha256(trajectory_bytes).hexdigest() != archived["hash"]:
            raise ValueError("The released query trajectory digest did not replay")
        hits = np.flatnonzero(old.first_clip >= 0)
        if len(hits) != archived["bad"] or hits.tolist() != [100]:
            raise ValueError("The published positive-control clipping case did not replay")
        print(f"archived positive control: {len(hits)}/{len(old.inputs)} clipped, full trajectory digest matched")
        report_hit(old, int(hits[0]))


if __name__ == "__main__":
    main()
