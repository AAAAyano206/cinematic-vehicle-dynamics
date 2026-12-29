"""Replay counter package 0 and attribute its first public probe limit."""

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np


RESEARCH = Path(__file__).resolve().parents[2]
COUNTER = RESEARCH / "2026-12-29-counter"
RIVAL = RESEARCH / "2026-12-29-rival"
sys.dont_write_bytecode = True


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replay():
    cause = load_module("counter_first_clip", COUNTER / "review/cause.py")
    archive = load_module("counter_public_archive", COUNTER / "archive.py")
    runtime = cause.runtime
    local = runtime.read(COUNTER / "results/local.json")["rows"][0]
    published = [row for row in runtime.read(COUNTER / "results/witness.json")["rows"]
                 if row["package"] == 0]
    public_row, _, query, _, _ = next(archive.cases())
    if not (public_row["task"] == local["task"] == "alpha"):
        raise RuntimeError("Expected alpha at counter package 0.")
    program = archive.program(public_row, "first")
    expression_hash = runtime.digest(program)
    models = ("start", "learn1", "learn2", "learn3")
    if (set(row["model"] for row in published) != set(models)
            or any(local["models"][name] != expression_hash for name in models)):
        raise RuntimeError("Expected the same archived program in all four deployments.")
    manifest = runtime.read(RIVAL / "seal.json")
    for name in ("runner.cpp", "runtime.py"):
        if runtime.sha(RIVAL / name) != manifest[f"research/2026-12-29-rival/{name}"]:
            raise RuntimeError(f"Frozen {name} hash mismatch.")
    points = np.unique(np.vstack([log["probe"] for log in local["logs"].values()]), axis=0)
    hz = cause.HZ

    with tempfile.TemporaryDirectory(prefix="onset-alpha-") as tmp:
        directory = Path(tmp)
        binary = directory / "batch.so"
        runtime.build(binary)
        runtime.load(binary)
        batch, bad, _ = runtime.rollout(program, points)
        public, public_bad, _ = runtime.rollout(program, query)
        public_hash = hashlib.sha256(b"".join(
            np.ascontiguousarray(public[field], dtype="<f8").tobytes() for field in ("q", "v", "f")
        )).hexdigest()
        if public_hash != public_row["models"]["first"]["hash"] or public_bad != 0:
            raise RuntimeError("Original public-query replay differs from its archive.")
        growth = np.max(abs(batch["v"]), axis=1) / (1.0 + 10.0 * points[:, 2])
        peak_row = int(growth.argmax())
        for row in published:
            if (row["points"] != len(points) or row["bad"] != bad
                    or row["above8"] != int(np.count_nonzero(growth > 8))
                    or row["peak"] != growth[peak_row] or row["witness"] != points[peak_row].tolist()):
                raise RuntimeError("Probe-union replay disagrees with the published diagnostic.")

        at_a_limit = np.isclose(abs(np.diff(batch["v"], axis=1)), 1e5 / hz, rtol=1e-10, atol=1e-10)
        candidates = np.flatnonzero(np.any(at_a_limit | (batch["f"] >= 1e6), axis=1))
        hits = [i for i in candidates if runtime.rollout(program, points[i:i + 1])[1]]
        if len(hits) != bad or len(hits) != 1:
            raise RuntimeError("Could not uniquely isolate the clipped probe.")
        row_index = int(hits[0])
        x = points[row_index:row_index + 1]
        trajectory, table, sizes, steps, nodes = cause.replay_instrumented(directory, program, x)
        for field in ("q", "v", "f"):
            if trajectory[field].tobytes() != batch[field][row_index:row_index + 1].tobytes():
                raise RuntimeError("The instrumented row differs from the probe-union trajectory.")

    raw_a = steps[:, cause.FIELDS.index("raw_a")]
    masked_f = steps[:, cause.FIELDS.index("masked_f")]
    accel_limit = abs(raw_a) > 1e5
    force_limit = masked_f > 1e6
    step = int(np.flatnonzero(accel_limit | force_limit)[0])
    stage = int(steps[step, 0])
    terms = cause.term_contributions(program[stage], table[stage], sizes[stage], nodes[step])
    witness = dict(zip(cause.FIELDS, steps[step]))
    reaction_coefficient = float(table[stage, 499, 3])
    for kind, field in (("acceleration", "expression_a"), ("force", "raw_f")):
        if not math.isclose(math.fsum(item[kind] for item in terms), witness[field], abs_tol=1e-8):
            raise RuntimeError(f"Unaccounted {kind} contribution.")
    largest_force = max(terms, key=lambda item: item["force"])
    lag_terms = []
    for term, item in zip(program[stage]["terms"], terms):
        if (not isinstance(term, int) and term[0] == 1
                and ((term[1] == 9 and term[2] in (1, 2)) or
                     (term[2] == 9 and term[1] in (1, 2)))):
            lag_terms.append(item)
    if len(lag_terms) != 2 or witness["previous_f"] <= 0.0:
        raise RuntimeError("Expected the two linear previous-force interactions in this branch.")
    without = witness["raw_f"] - largest_force["force"]
    without_mask = max(0.0, without) if witness["q"] > 0 else 0.0
    feature_steps = np.flatnonzero(np.any(abs(nodes[:, :, 0]) > 1e5, axis=1))
    return dict(
        package=0, task="alpha", hz=hz, probe_union_count=len(points), probe_union_index=row_index,
        parameters=x[0].tolist(), models=list(models), expression_hash=expression_hash,
        public_query_count=len(query), public_query_hash=public_hash, public_query_clips=public_bad,
        max_growth_union_index=peak_row, max_growth_union_x=points[peak_row].tolist(),
        max_growth_union=float(growth[peak_row]), witness_growth=float(growth[row_index]),
        peak_speed=float(np.max(abs(trajectory["v"]))), step=step, seconds=step / hz,
        stage=cause.STAGES[stage], triggers=dict(acceleration=bool(accel_limit[step]), force=bool(force_limit[step])),
        clip_counts=dict(acceleration=int(accel_limit.sum()), force=int(force_limit.sum())),
        first_feature_limit=int(feature_steps[0]) if len(feature_steps) else None,
        reaction_coefficient=reaction_coefficient,
        previous_force_gain=math.fsum(item["force"] for item in lag_terms) / witness["previous_f"],
        previous_force_terms=[item["index"] for item in lag_terms],
        criterion_without_largest_force_at_same_state=dict(
            term=largest_force["index"], masked_f=without_mask,
            raw_a=witness["expression_a"] + reaction_coefficient * without_mask,
        ),
        before=dict(zip(cause.FIELDS, steps[step - 1])) if step else None, witness=witness,
        next_q=float(trajectory["q"][0, step + 1]), next_v=float(trajectory["v"][0, step + 1]),
        next_f=float(trajectory["f"][0, step + 1]) if step + 1 < cause.STEPS else None,
        term_contributions=terms,
    )


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
