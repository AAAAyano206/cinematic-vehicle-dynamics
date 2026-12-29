"""Read-only replay and first-step clipping attribution for the public psi case."""

import ctypes
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


RESEARCH = Path(__file__).resolve().parents[2]
RIVAL = RESEARCH / "2026-12-29-rival"
EVENTS = RESEARCH / "2026-12-29-events"
sys.dont_write_bytecode = True
sys.path[:0] = [str(RIVAL), str(EVENTS / "code")]
import runtime


HZ = 4800
STEPS = 1536
INDEX = 100
STAGES = ("contact_loading", "contact_unloading", "gap_outgoing", "gap_returning")
VARIABLES = ("1", "q/.1", ".1*v", "a-1", "b-1", "u", "t/.32", "peak/.1",
             "impulse/100", "last_f/10000", "memory[0]", "memory[1]", "memory[2]")
FIELDS = ("stage", "q", "v", "expression_a", "raw_f", "masked_f", "reaction_a",
          "raw_a", "applied_a", "applied_f", "peak", "impulse", "previous_f")


def restore(value):
    if isinstance(value, int):
        return value
    op, a, b, threshold = value
    return op, restore(a), restore(b), threshold


def instrument(source):
    edits = (
        ("double *v, double *force, int *counts){",
         "double *v, double *force, int *counts, double *steps, double *nodes){"),
        ("    w=std::clamp(w,-1.e5,1.e5);",
         "    nodes[(k*496+j)*2]=w;\n"
         "    w=std::clamp(w,-1.e5,1.e5);\n"
         "    nodes[(k*496+j)*2+1]=w;"),
        ("   f=pos>0?std::max(0.,f):0;",
         "   const double expression_a=acc, raw_f=f;\n"
         "   f=pos>0?std::max(0.,f):0;"),
        ("   if(std::abs(acc)>1e5 || f>1e6)clipped=true;",
         "   if(std::abs(acc)>1e5 || f>1e6)clipped=true;\n"
         "   const double record[]={double(stage),pos,vel,expression_a,raw_f,f,"
         "code[6*(stage*500+499)+3]*f,acc,std::clamp(acc,-1e5,1e5),"
         "std::min(f,1e6),peak,J,previous};\n"
         "   std::copy(record,record+13,steps+13*k);"),
    )
    for marker, replacement in edits:
        if source.count(marker) != 1:
            raise RuntimeError(f"Unexpected runner at {marker!r}")
        source = source.replace(marker, replacement)
    return source


def replay_instrumented(directory, program, x):
    runtime.build(directory / "original.so")
    runtime.load(directory / "original.so")
    original, bad, _ = runtime.rollout(program, x)
    source = directory / "diagnostic.cpp"
    source.write_text(instrument((RIVAL / "runner.cpp").read_text()))
    binary = directory / "diagnostic.so"
    subprocess.run(
        ["c++", "-std=c++17", "-ffp-contract=off", "-O3", "-fPIC", "-shared",
         str(source), "-o", str(binary)], check=True,
    )
    library = ctypes.CDLL(str(binary))
    library.integrate.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 9
    library.integrate.restype = ctypes.c_int
    table, sizes = runtime.pack(program)
    q, v, f = (np.empty_like(original[key]) for key in ("q", "v", "f"))
    steps = np.empty((STEPS, len(FIELDS)))
    nodes = np.full((STEPS, 496, 2), np.nan)
    counts = np.zeros((1, 4), dtype=np.int32)
    status = library.integrate(1, *(array.ctypes.data for array in
                                   (x, table, sizes, q, v, f, counts, steps, nodes)))
    if not (status == bad == 1):
        raise RuntimeError("Expected exactly one clipped trajectory.")
    for name, values in zip(("q", "v", "f"), (q, v, f)):
        if values.tobytes() != original[name].tobytes():
            raise RuntimeError(f"Diagnostic changed the frozen trajectory for {name}.")
    return original, table, sizes, steps, nodes


def term_text(term):
    if isinstance(term, int):
        return VARIABLES[term]
    op, a, b, k = term
    x = term_text(a)
    if op in (0, 2, 3):
        return (x if op == 0 else f"abs({x})" if op == 2 else f"sqrt(abs({x}))")
    if op == 1:
        return f"({x})*({term_text(b)})"
    if op in (4, 7):
        return f"max(0, {x}-{k:.8g})" if op == 4 else f"max(0, {k:.8g}-{x})"
    if op in (5, 6):
        return f"{'sin' if op == 5 else 'cos'}(({x})*{k:.8g})"
    return f"1[{x}{'>' if op == 8 else '<'}{k:.8g}]"


def term_contributions(model, table, size, node_values):
    symbols = list(range(len(VARIABLES)))
    for op, left, right, parameter, _, _ in table[:size]:
        symbols.append((int(op), symbols[int(left)], symbols[int(right)], parameter))
    slots = {key: i for i, key in enumerate(symbols[len(VARIABLES):])}
    parts = []
    for index, (term, (a_weight, f_weight)) in enumerate(zip(model["terms"], model["weights"])):
        compiled_slot = slots[(0, term, 0, 0.0)]
        raw, value = map(float, node_values[compiled_slot])
        parts.append(dict(index=index, term=term_text(term), raw=raw, value=value,
                          a_weight=a_weight, f_weight=f_weight,
                          acceleration=a_weight * value, force=f_weight * value))
    return parts


def diagnostic():
    data = RIVAL / "results"
    predictions = runtime.read(data / "predictions.json")
    lock = runtime.read(data / "lock.json")
    if lock["predictions"] != runtime.sha(data / "predictions.json"):
        raise RuntimeError("Prediction archive hash mismatch.")
    seal = RIVAL / "seal.json"
    if lock["source"] != runtime.sha(seal):
        raise RuntimeError("Source manifest hash mismatch.")
    manifest = runtime.read(seal)
    for name in ("runtime.py", "runner.cpp"):
        if manifest[f"research/2026-12-29-rival/{name}"] != runtime.sha(RIVAL / name):
            raise RuntimeError(f"Frozen {name} hash mismatch.")
    row = predictions["rows"][1]
    record = row["log"]["first"]
    if row["task"] != "psi":
        raise RuntimeError("Expected the first psi batch in row 1.")
    program = [dict(model, terms=list(map(restore, model["terms"]))) for model in record["guarded"]]
    if runtime.digest(program) != row["models"]["first"]["expression"]:
        raise RuntimeError("Guarded expression hash mismatch.")
    seed = np.random.SeedSequence(predictions["seeds"][0]).spawn(2)[1]
    support, pool, query = runtime.inputs(seed)
    if runtime.digest([np.vstack([support, pool[:24]]).tolist(), query.tolist()]) != row["coordinates"]:
        raise RuntimeError("Public material coordinates changed.")
    x = np.ascontiguousarray(query[INDEX:INDEX + 1])

    with tempfile.TemporaryDirectory(prefix="counter-cause-") as tmp:
        trajectory, table, sizes, steps, nodes = replay_instrumented(Path(tmp), program, x)
        batch, bad, _ = runtime.rollout(program, query)
        digest = hashlib.sha256()
        for field in ("q", "v", "f"):
            digest.update(np.ascontiguousarray(batch[field], dtype="<f8").tobytes())
            if batch[field][INDEX:INDEX + 1].tobytes() != trajectory[field].tobytes():
                raise RuntimeError("Focused replay differs from the public-batch replay.")
        if digest.hexdigest() != row["models"]["first"]["hash"] or bad != row["models"]["first"]["bad"]:
            raise RuntimeError("Public-batch trajectory or limit count mismatch.")

    raw_a = steps[:, FIELDS.index("raw_a")]
    raw_f = steps[:, FIELDS.index("masked_f")]
    flags = (abs(raw_a) > 1e5) | (raw_f > 1e6)
    step = int(np.flatnonzero(flags)[0])
    stage = int(steps[step, 0])
    terms = term_contributions(program[stage], table[stage], sizes[stage], nodes[step])
    previous_stage = int(steps[step - 1, 0])
    previous_terms = term_contributions(program[previous_stage], table[previous_stage],
                                       sizes[previous_stage], nodes[step - 1])
    if not math.isclose(math.fsum(row["acceleration"] for row in terms),
                        steps[step, FIELDS.index("expression_a")], abs_tol=1e-8):
        raise RuntimeError("Unaccounted acceleration contributions.")
    if not math.isclose(math.fsum(row["force"] for row in terms),
                        steps[step, FIELDS.index("raw_f")], abs_tol=1e-8):
        raise RuntimeError("Unaccounted force contributions.")
    clipped_nodes = np.flatnonzero(np.any(abs(nodes[:, :, 0]) > 1e5, axis=1))
    first_node_limit = int(clipped_nodes[0]) if len(clipped_nodes) else None
    previous_other_stage = np.flatnonzero(steps[:step, 0] != stage)
    stage_entry = int(previous_other_stage[-1] + 1) if len(previous_other_stage) else 0
    biggest = max(terms, key=lambda term: abs(term["acceleration"]))
    print(json.dumps(dict(
        task="psi", batch=1, index=INDEX, parameters=x[0].tolist(), hz=HZ, step=step,
        seconds=step / HZ, stage=STAGES[stage], previous=dict(zip(FIELDS, steps[step - 1])),
        witness=dict(zip(FIELDS, steps[step])), next_q=float(trajectory["q"][0, step + 1]),
        next_v=float(trajectory["v"][0, step + 1]), first_node_limit=first_node_limit,
        reported_clip_steps=int(flags.sum()), first_decision=record["decision"],
        entry=dict(step=stage_entry, **dict(zip(FIELDS, steps[stage_entry]))),
        same_as_start=row["models"]["start"]["expression"] == row["models"]["first"]["expression"],
        window=[dict(step=k, **dict(zip(FIELDS, steps[k]))) for k in range(max(0, step - 5), step + 2)],
        term_contributions=terms, previous_terms=previous_terms,
        acceleration_without_largest_at_same_state=float(raw_a[step] - biggest["acceleration"]),
        trajectory_hash=digest.hexdigest(),
    ), indent=2, allow_nan=False))


if __name__ == "__main__":
    diagnostic()
