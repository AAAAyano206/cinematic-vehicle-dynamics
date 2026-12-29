"""Join onset's archived physical errors to reconstructed probe-level alarms."""

import copy
import json
from pathlib import Path
import sys
import tempfile

import numpy as np


RESEARCH = Path(__file__).resolve().parents[2]
ONSET = RESEARCH / "2026-12-30-onset"
COUNTER = RESEARCH / "2026-12-29-counter"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ONSET))
import learn


METRICS = ("q_rmse_m", "v_rmse_m_s", "f_rmse_n")
CHANNELS = ("q", "v", "f")
CLASSES = ("beneficial", "worse", "mixed", "equal")
ARMS = ("onset", "adaptive")


def deployment(start, archive):
    program = copy.deepcopy(start)
    for generation in (1, 2, 3):
        log = archive["logs"][f"learn{generation}"]
        if learn.digest(program) != log["parent"]:
            raise RuntimeError("Archived parent expression mismatch.")
        if log["selected"] is not None:
            trial = log["trials"][log["selected"]]
            event = log.get("observations", [log])[-1]["event"]
            block = program[int(event[2])]
            block["terms"].append(learn.restore(trial["term"]))
            block["weights"].append(trial["weight"])
        if learn.digest(program) != log["winner"]:
            raise RuntimeError("Archived winner expression mismatch.")
    if learn.digest(program) != archive["models"]["learn3"]:
        raise RuntimeError("Archived terminal expression mismatch.")
    return program


def probe_alarms(program, x):
    """Use the frozen interpreter and onset's read-only per-row instrumentation."""
    base, growth, bad = learn.test(program, x)
    table, sizes = learn.runtime.pack(program)
    counts = np.zeros((len(x), 4), dtype=np.int32)
    output = np.zeros((len(x), 528))
    snapshots = [np.empty_like(base[key]) for key in CHANNELS]
    learn.setlevel(4.0)
    status = learn.tracefn(len(x), *(arr.ctypes.data for arr in
                                    (x, table, sizes, *snapshots, counts, output)))
    clipped = output[:, 0] == 2
    if status != bad or bad != int(clipped.sum()):
        raise RuntimeError("Instrumented and frozen clip counts differ.")
    for key, restored in zip(CHANNELS, snapshots):
        if base[key].tobytes() != restored.tobytes():
            raise RuntimeError(f"Instrumented baseline changed {key}.")
    return base, growth, clipped


def classify(before, after):
    delta = after - before
    lower = (delta < 0).any(axis=1)
    higher = (delta > 0).any(axis=1)
    classes = np.select([lower & higher, lower, higher], ["mixed", "beneficial", "worse"], default="equal")
    return delta, classes


def count(classes, mask, changed):
    return {
        **{label: int(np.count_nonzero(mask & (classes == label))) for label in CLASSES},
        "trajectory_changed": int(np.count_nonzero(mask & changed)),
        "trajectory_changed_equal_rmse": int(np.count_nonzero(mask & changed & (classes == "equal"))),
    }


def compare(x, growth, clipped, base, before, after, measured):
    delta, classes = classify(before, after)
    alarm = clipped | (growth > 8)
    changed = np.logical_or.reduce([(base[key] != measured[key]).any(axis=1) for key in CHANNELS])
    if np.any((~changed) & (classes != "equal")):
        raise RuntimeError("Archived RMSE changes on an identical trajectory.")
    detail = []
    for index in np.flatnonzero(changed):
        detail.append(dict(
            index=int(index), x=x[index].tolist(), start_growth=float(growth[index]),
            start_clipped=bool(clipped[index]), start_alarm=bool(alarm[index]),
            classification=str(classes[index]), start_rmse=before[index].tolist(),
            candidate_rmse=after[index].tolist(), delta_rmse=delta[index].tolist(),
        ))
    return dict(
        start_alarm_count=int(alarm.sum()), start_clip_count=int(clipped.sum()),
        start_growth_alarm_count=int((growth > 8).sum()),
        unalerted=count(classes, ~alarm, changed), alerted=count(classes, alarm, changed),
        changed_details=detail,
    )


def analyse():
    records = ONSET / "results"
    physical = {row["package"]: row["measured"] for row in learn.read(records / "physical.json")["rows"]}
    archived = {name: learn.read(records / f"{name}.json")["rows"] for name in ARMS}
    local = learn.read(COUNTER / "results/local.json")["rows"]
    output = []
    for package, (source, support, _, _, _) in enumerate(learn.cases()):
        if package not in physical:
            continue
        original = local[package]
        x = np.ascontiguousarray(np.unique(np.vstack([row["probe"] for row in original["logs"].values()]), axis=0))
        start = learn.restore_parent(original, source, support[3::4])
        key = learn.digest(start)
        if key != original["models"]["learn3"]:
            raise RuntimeError("Counter's final expression mismatch.")
        base, growth, clipped = probe_alarms(start, x)
        archive = physical[package]
        before = np.array(archive["start"]["errors"])
        if len(x) != 300 or before.shape != (len(x), len(METRICS)):
            raise RuntimeError("Probe coordinates do not match archived error rows.")
        if clipped.sum() != archive["start"]["clips"] or any(
                np.max(abs(base[field])) != peak for field, peak in zip(CHANNELS, archive["start"]["peak"])):
            raise RuntimeError("Replayed baseline differs from the physical archive.")
        result = dict(package=package, task=source["task"], coordinates=len(x), arms={})
        replayed = {key: (base, int(clipped.sum()))}
        for arm in ARMS:
            archive_row = archived[arm][package]
            if archive_row["task"] != source["task"] or archive_row["models"]["start"] != key:
                raise RuntimeError("Onset's baseline does not match counter.")
            model = deployment(start, archive_row)
            model_key = learn.digest(model)
            if model_key not in replayed:
                trajectory, bad, _ = learn.rollout(model, x)
                replayed[model_key] = trajectory, bad
            trajectory, bad = replayed[model_key]
            after = np.array(archive[arm]["errors"])
            if (after.shape != before.shape or bad != archive[arm]["clips"]
                    or not np.isfinite(before).all() or not np.isfinite(after).all()
                    or any(np.max(abs(trajectory[field])) != peak
                           for field, peak in zip(CHANNELS, archive[arm]["peak"]))):
                raise RuntimeError("Replayed candidate differs from the physical archive.")
            result["arms"][arm] = compare(x, growth, clipped, base, before, after, trajectory)
        output.append(result)
    if {r["package"] for r in output} != set(physical):
        raise RuntimeError("A physical error package was not joined.")
    totals = {
        arm: {
            group: {label: sum(row["arms"][arm][group][label] for row in output) for label in CLASSES}
            for group in ("unalerted", "alerted")
        } for arm in ARMS
    }
    return dict(metrics=METRICS, totals=totals, rows=output)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="separate-gain-") as tmp:
        learn.setup(Path(tmp))
        print(json.dumps(analyse(), indent=2, allow_nan=False))
