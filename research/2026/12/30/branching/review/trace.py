"""Rebuild the two public active-12 terminal direction errors and their neighbors."""

import json
from pathlib import Path
import sys
import tempfile

import numpy as np


RESEARCH = Path(__file__).resolve().parents[2]
SEPARATE = RESEARCH / "2026-12-30-separate"
sys.dont_write_bytecode = True
sys.path.insert(0, str(SEPARATE))
import active


HZ = 4800
BUDGET = 12
CHANNELS = ("q", "v", "f")


def event_trace(trajectory, index):
    q = trajectory["q"][index]
    v = trajectory["v"][index]
    contact = q > 0.0
    starts = np.flatnonzero(contact & ~np.r_[False, contact[:-1]])
    ends = np.flatnonzero(~contact & np.r_[False, contact[:-1]])
    unloading = 1 + np.flatnonzero((v[:-1] > 0.0) & (v[1:] <= 0.0))
    gap_turn = 1 + np.flatnonzero((~contact[:-1]) & (~contact[1:]) & (v[:-1] < 0.0) & (v[1:] >= 0.0))
    episodes = []
    force = trajectory["f"][index]
    for first in starts:
        later = ends[ends > first]
        last = int(later[0]) if len(later) else len(q)
        episodes.append(dict(
            first_step=int(first), separating_step=last if last < len(q) else None,
            unloading_steps=unloading[(unloading > first) & (unloading < last)].tolist(),
            loaded_steps=int(np.count_nonzero(force[first:last] > 0.0)),
        ))
    observed = active.readout({key: trajectory[key][index:index + 1] for key in CHANNELS}, HZ)[0]
    return dict(
        terminal_q=float(q[-1]), terminal_v=float(v[-1]),
        terminal_phase=("contact" if contact[-1] else "gap") + (
            "_positive_v" if v[-1] > 0.0 else "_negative_v" if v[-1] < 0.0 else "_zero_v"
        ),
        episodes=episodes, gap_turns=gap_turn.tolist(),
        official_readout=[float(value) if np.isfinite(value) else None for value in observed],
    )


def load_receipts():
    archive = SEPARATE / "results"
    receipts = active.read(archive / "receipts.json")
    for name in ("policy.py", "freeze.py", "score.py", "active.py", "results/frozen.json",
                 "results/test.json", "results/active.json"):
        if receipts[name][1] != active.sha(SEPARATE / name):
            raise RuntimeError(f"Archive receipt mismatch for {name}.")
    frozen = active.read(archive / "frozen.json")
    tests = active.read(archive / "test.json")
    records = active.read(archive / "active.json")
    if (frozen["code"] != active.sha(SEPARATE / "policy.py")
            or tests["lock"] != active.sha(archive / "frozen.json")
            or records["lock"] != active.sha(archive / "test.json")):
        raise RuntimeError("Frozen policy, grid and active result do not share the archived lock.")
    return frozen, tests, records


def rolled(pair, points):
    results = [active.test(model, points) for model in pair]
    if any(bad for _, _, bad in results):
        raise RuntimeError("Unexpected clip in the frozen pair.")
    return [result[0] for result in results]


def features(points, pair, clauses):
    a, b = pair
    values = active.policy.features(points, a, b)
    changes = np.logical_or.reduce([(a[k] != b[k]).any(1) for k in CHANNELS])
    allowed = active.policy.fire(values, clauses) & changes
    return values, np.column_stack(list(values.values())), allowed


def row_events(pair, truth, pair_index, truth_index):
    return dict(adaptive=event_trace(pair[0], pair_index), onset=event_trace(pair[1], pair_index),
                truth=event_trace(truth, truth_index))


def compare_frozen_group(predicted, ids, truth, archive):
    before, after = (
        active.scores({k: prediction[k][ids] for k in CHANNELS}, truth)
        for prediction in predicted
    )
    np.testing.assert_allclose(after - before, np.array(archive["deltas"])[ids], rtol=1e-10, atol=1e-11)
    return before, after


def replay():
    frozen, tests, archive = load_receipts()
    targets = {item["target"]: next(row for row in item["rows"]
                                   if row["n"] == BUDGET and row["arm"] == "active")
               for item in archive["rows"]}
    failures = []
    for package, (row, support, query, trace, _) in enumerate(active.cases()):
        if package not in targets:
            continue
        record = targets[package]
        test = tests["rows"][package]
        ids = np.array(record["query"], dtype=np.intp)
        archived_query = np.array(test["query"]["deltas"])
        bad = ids[archived_query[ids, 3] > 0.0]
        if len(bad) != record["worse"][3]:
            raise RuntimeError("Terminal sign counts differ from the active receipt.")
        if not len(bad):
            continue

        grid, pair = active.models(package, row, support)
        clauses = frozen["sources"][str(test["source"])]["policies"]["learn3"]
        grid_pair, query_pair = rolled(pair, grid), rolled(pair, query)
        feature_map, x, eligible = features(grid, grid_pair, clauses)
        names = list(feature_map)
        _, u, allowed = features(query, query_pair, clauses)
        for group, points, mask in (("grid", grid, eligible), ("query", query, allowed)):
            recorded = test[group]
            if (active.digest(points.tolist()) != recorded["coordinates"]
                    or np.flatnonzero(mask).tolist() != recorded["records"][recorded["keys"]["learn3"]]["used"]):
                raise RuntimeError("Eligibility mask or coordinate hash changed.")

        mean, std = x.mean(0), np.maximum(x.std(0), 1e-9)
        x, u = (x - mean) / std, (u - mean) / std
        seen = active.order(x, np.flatnonzero(eligible))
        if seen.tolist() != record["seen"]:
            raise RuntimeError("Active 12-point order changes from the archive.")
        labels = np.array(test["grid"]["deltas"])[seen, :3]
        safe = (labels <= 0.0).all(1) & (labels < 0.0).any(1)
        distances = active.distance(u, x[seen])
        nearest = distances.argmin(axis=1)
        accept = allowed & safe[nearest]
        if np.flatnonzero(accept).tolist() != record["query"]:
            raise RuntimeError("Replayed neighbor decisions differ from the archive.")
        a, b = query_pair
        chosen = {key: np.where(accept[:, None], b[key], a[key]) for key in CHANNELS}
        if active.checksum(chosen) != record["hash"]:
            raise RuntimeError("Replayed chosen trajectories differ from the active receipt.")

        neighbors = seen[nearest[bad]]
        unique_neighbors, neighbor_map = np.unique(neighbors, return_inverse=True)
        truth = trace(row["task"], np.vstack([query[bad], grid[unique_neighbors]]), HZ)
        query_truth = {k: truth[k][:len(bad)] for k in CHANNELS}
        neighbor_truth = {k: truth[k][len(bad) + neighbor_map] for k in CHANNELS}
        query_before, query_after = compare_frozen_group(query_pair, bad, query_truth, test["query"])
        compare_frozen_group(grid_pair, neighbors, neighbor_truth, test["grid"])
        if not ((query_before[:, 3] == 0.0).all() and (query_after[:, 3] == 1.0).all()):
            raise RuntimeError("Fresh public truth does not reproduce the sign-error transition.")
        for i, (qid, gid) in enumerate(zip(bad, neighbors)):
            rank = int(nearest[qid])
            separation = (u[qid] - x[gid])**2
            top = np.argsort(-separation)[:5]
            order = np.argsort(distances[qid], kind="stable")
            failures.append(dict(
                package=package, task=row["task"], query_index=int(qid), query_x=query[qid].tolist(),
                neighbor_grid_index=int(gid), neighbor_label_order=rank + 1, neighbor_x=grid[gid].tolist(),
                squared_distance=float(distances[qid, rank]), seen=seen.tolist(),
                runner_up_grid_index=int(seen[order[1]]), runner_up_squared_distance=float(distances[qid, order[1]]),
                feature_count=len(names), top_feature_squares={names[t]: float(separation[t]) for t in top},
                neighbor_rmse_delta=labels[rank].tolist(), query_error_delta=archived_query[qid].tolist(),
                query=row_events(query_pair, truth, int(qid), i),
                neighbor=row_events(grid_pair, truth, int(gid), int(neighbor_map[i]) + len(bad)),
                chosen_query_hash=record["hash"],
            ))
    if len(failures) != 2:
        raise RuntimeError("Expected exactly two previously published sign errors.")
    return dict(hz=HZ, budget=BUDGET, failures=failures)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="branching-trace-") as tmp:
        active.setup(Path(tmp))
        print(json.dumps(replay(), indent=2, allow_nan=False))
