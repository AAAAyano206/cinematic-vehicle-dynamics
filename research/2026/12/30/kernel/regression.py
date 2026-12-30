"""Replay cached Frontier branch choices on the previously disclosed fixed suite."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.dont_write_bytecode = True
FRONTIER = Path(__file__).resolve().parents[1] / "2026-12-30-frontier"
sys.path.insert(0, str(FRONTIER))

import numpy as np
import grammar

SOURCE = FRONTIER / "results"
ACTIVE_PACKAGE = 21
COUNTS = {"packages": 24, "probes": 7200, "queries": 3072, "grids": 96}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_bank():
    read = grammar.read
    sha = grammar.sha
    grammar_path = SOURCE / "grammar.json"
    lock = read(grammar_path)
    causal = read(SOURCE / "causal.json")
    require(lock["code"] == sha(FRONTIER / "grammar.py"), "grammar code digest mismatch")
    require(lock["parent"] == sha(SOURCE / "causaltest.json"), "grammar parent digest mismatch")
    require(
        read(SOURCE / "causaltest.json")["parent"] == sha(SOURCE / "causal.json"),
        "causal evaluation parent digest mismatch",
    )
    require(causal["code"] == sha(FRONTIER / "causal.py"), "causal code digest mismatch")
    require(
        causal["parents"] == [sha(SOURCE / name) for name in ("shadow.json", "jet.json")],
        "causal program lineage mismatch",
    )

    records = lock["active"]
    environment_ids = [(record["seed"], record["index"]) for record in records]
    selected_records = [log["pool"][i] for log in lock["logs"] for i in log["active"]]
    require(len(records) == len(set(environment_ids)) == 24, "expected 24 active environments")
    require([len(log["active"]) for log in lock["logs"]] == [8, 8, 8], "invalid round sizes")
    require([{k: v for k, v in row.items() if k != "costs"} for row in records] == selected_records,
            "active environments differ from selection logs")
    features, regret = grammar.arrays(records)
    require(features.shape == (72, 8) and regret.shape == (72, 2), "invalid grammar arrays")
    require(np.isfinite(features).all() and np.isfinite(regret).all(), "non-finite grammar arrays")

    parents, _, original = grammar.start_programs()
    require(original == lock["original"], "original selector mismatch")
    require(len(parents) == 3, "expected three ordered parent programs")
    programs = {}
    decisions = []

    def validate_branch(branch, anchor):
        require(len(branch) == 6 and branch[0]["h"] == anchor, "branch anchor or budget mismatch")
        for trial in branch:
            require(grammar.digest(trial["model"]) == trial["h"], "branch program digest mismatch")

    for env_no, (record, env_id) in enumerate(zip(records, environment_ids)):
        anchor = grammar.digest(record["model"])
        fresh = lock["cache"][anchor]
        validate_branch(fresh, anchor)
        for parent_no, parent in enumerate(parents):
            parent_hash = grammar.digest(parent)
            direct = causal["cache"][parent_hash]
            validate_branch(direct, parent_hash)
            incumbent = direct[0]
            winners = [grammar.choose(incumbent, branch) for branch in (fresh, direct)]
            require([w["cost"] for w in winners] == record["costs"][parent_no],
                    f"development cost mismatch for {env_id}, parent {parent_no}")
            for trial in [incumbent, *winners]:
                programs[trial["h"]] = trial["model"]
            i = len(decisions)
            decisions.append(dict(slot=i, environment=list(env_id), active_round=env_no // 8 + 1,
                                  trajectory_batch=record["g"], parent_index=parent_no,
                                  incumbent=parent_hash, branches=[w["h"] for w in winners],
                                  x=features[i].tolist(), regret=regret[i].tolist()))
    return sha(grammar_path), lock, decisions, programs


def replay(programs):
    jet_path = SOURCE / "jet.json"
    jet = grammar.read(jet_path)
    archived = grammar.read(SOURCE / "jetcheck.json")
    require(jet["code"] == grammar.sha(FRONTIER / "jet.py"), "jet code digest mismatch")
    require(archived["sha"] == grammar.sha(jet_path), "baseline replay lineage mismatch")
    key = str(ACTIVE_PACKAGE)
    source = jet["rows"][key]
    active = dict(source, programs={**source["programs"], **programs},
                  deployed={**source["deployed"], **{f"kernel-{h}": h for h in programs}})
    check = grammar.lab.check
    original_models = check.models
    probe_sizes = {}

    def counted_models(index, row, training):
        grid, pair = original_models(index, row, training)
        probe_sizes[index] = len(grid)
        return grid, pair

    # The original evaluator reads the six disclosed truth archives and computes
    # their frozen queries and probes. Native compilation stays outside the repo.
    with tempfile.TemporaryDirectory(prefix="kernel-fixed-") as tmp:
        grammar.lab.setup_lag(Path(tmp))
        with patch.multiple(check, models=counted_models, rollout=grammar.roll,
                            test=grammar.lab.probe, unpack=lambda model: model):
            rows = check.evaluate({key: active})

    require(len(rows) == len(archived["rows"]) == COUNTS["packages"], "fixed package count mismatch")
    for i, (actual, old) in enumerate(zip(rows, archived["rows"])):
        if i == ACTIVE_PACKAGE:
            require(actual["task"] == old["task"] == "psi", "active package mismatch")
            require(all(actual["arms"][arm] == h for arm, h in old["arms"].items()),
                    "jet baseline arms mismatch")
            require(all(actual["models"][h] == score for h, score in old["models"].items()),
                    "jet baseline arrays or trajectory digests mismatch")
        else:
            require(actual == old, f"non-active package {i} differs from frozen replay")

    start = [r["models"][r["arms"]["start"]] for r in rows]
    counts = dict(packages=len(rows), probes=sum(probe_sizes.values()),
                  queries=sum(len(r["errors"]) for r in start),
                  grids=sum(len(r["table"]["stats"]) for r in start))
    require(counts == COUNTS and len(probe_sizes) == counts["packages"], "fixed coverage mismatch")
    scores = rows[ACTIVE_PACKAGE]["models"]
    require(all(len(scores[h]["errors"]) == 128 and len(scores[h]["griderrors"]) == 300
                and len(scores[h]["table"]["stats"]) == 4 for h in programs),
            "incomplete active-model scores")
    inactive = [r for i, r in enumerate(start) if i != ACTIVE_PACKAGE]
    return grammar.sha(SOURCE / "jetcheck.json"), counts, scores, inactive


def default_policies(lock, decisions):
    x = np.array([row["x"] for row in decisions])
    original = lock["original"]
    require(original["index"] == 1 and original["sign"] == -1, "unknown original rule")
    return {
        "parent": [1] * len(decisions),
        "measurement": [0] * len(decisions),
        "original": (x[:, 0] < original["threshold"]).astype(int).tolist(),
        "grammar-learn3": grammar.prediction(lock["logs"][-1]["methods"]["learn"]["rule"], x).tolist(),
        "grammar-cut3": grammar.prediction(lock["logs"][-1]["methods"]["cut"]["rule"], x).tolist(),
        "development-oracle": np.argmin([row["regret"] for row in decisions], axis=1).tolist(),
    }


def load_actions(path, expected_sha, count):
    data = json.load(sys.stdin) if path == "-" else json.loads(Path(path).read_text())
    require(data["grammar_sha256"] == expected_sha, "action file is tied to a different grammar lock")
    require(isinstance(data["policies"], dict) and data["policies"], "specify one or more policies")
    for name, actions in data["policies"].items():
        require(isinstance(actions, list) and len(actions) == count,
                f"{name}: expected {count} actions in ledger order")
        require(all(type(a) is int and a in (0, 1) for a in actions), f"{name}: actions must be 0 or 1")
    return data["policies"]


def score_policies(decisions, policies, scores, inactive, comparisons, details=False):
    inactive_bad = sum(r["bad"] + r["gridbad"] for r in inactive)
    inactive_alarms = sum(r["alarms"] for r in inactive)
    hashes = {name: [d["branches"][a] for d, a in zip(decisions, actions)]
              for name, actions in policies.items()}
    hashes["incumbent"] = [d["incumbent"] for d in decisions]
    arrays = {h: (np.array(s["errors"]), np.array(s["griderrors"]))
              for h, s in scores.items()}
    cache = {}

    def compare(h, ref):
        if (h, ref) not in cache:
            a, b = scores[h], scores[ref]
            query, probe = (int(np.any(u > v, axis=1).sum())
                            for u, v in zip(arrays[h], arrays[ref]))
            strict = int(grammar.lab.improves(a["table"], b["table"])[1].sum())
            bad = inactive_bad + a["bad"] + a["gridbad"]
            cache[h, ref] = dict(query_harms=query, probe_harms=probe, strict=strict, bad=bad,
                                 different_program=h != ref,
                                 passed=query == probe == bad == 0 and strict == 4)
        return cache[h, ref]

    def metrics(name, reference):
        rows = [compare(h, ref) for h, ref in zip(hashes[name], hashes[reference])]
        return dict(different_programs=sum(r["different_program"] for r in rows),
                    decisions_with_query_harm=sum(r["query_harms"] > 0 for r in rows),
                    decisions_with_probe_harm=sum(r["probe_harms"] > 0 for r in rows),
                    query_harm_sum=sum(r["query_harms"] for r in rows),
                    probe_harm_sum=sum(r["probe_harms"] for r in rows),
                    decisions_with_any_strict_grid=sum(r["strict"] > 0 for r in rows),
                    decisions_passing_pair_gate=sum(r["passed"] for r in rows))

    output = {}
    for name, actions in policies.items():
        losses = [row["regret"][action] for row, action in zip(decisions, actions)]
        selected = hashes[name]
        force = [arrays[h][0][:, 2].mean() for h in selected]
        output[name] = dict(action_one=sum(actions), unique_programs=len(set(selected)),
                            mean_development_regret=float(np.mean(losses)),
                            worst_development_regret=max(losses),
                            fixed_mean_query_force_rmse=float(np.mean(force)),
                            decisions_with_limits=sum(
                                inactive_bad + scores[h]["bad"] + scores[h]["gridbad"] > 0
                                for h in selected),
                            max_speed_alarms=max(inactive_alarms + scores[h]["alarms"] for h in selected),
                            vs_parent_action=metrics(name, "parent"),
                            vs_incumbent=metrics(name, "incumbent"))
        if details:
            output[name]["decisions"] = [
                dict(slot=i, action=action, program=h, query_force_rmse=float(force[i]),
                     vs_parent_action=compare(h, hashes["parent"][i]),
                     vs_incumbent=compare(h, hashes["incumbent"][i]))
                for i, (action, h) in enumerate(zip(actions, selected))
            ]
    return output, [dict(policy=a, reference=b, **metrics(a, b)) for a, b in comparisons]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", action="store_true", help="print ordered decisions without replay")
    parser.add_argument("--actions", metavar="FILE", help="JSON action manifest, or '-' for stdin")
    parser.add_argument("--details", action="store_true", help="include per-decision physical metrics")
    parser.add_argument("--compare", nargs=2, action="append", default=[], metavar=("POLICY", "BASELINE"))
    args = parser.parse_args()
    lock_hash, lock, decisions, programs = load_bank()
    header = dict(grammar_sha256=lock_hash, active_environments=24, decisions=len(decisions),
                  training_prefixes=[8, 16, 24], selected_program_bank=len(programs),
                  action_encoding={"0": "measurement branch", "1": "parent correction branch"})
    if args.ledger:
        print(json.dumps(dict(header, ledger=decisions), allow_nan=False))
        return
    policies = default_policies(lock, decisions)
    if args.actions:
        custom = load_actions(args.actions, lock_hash, len(decisions))
        require(not set(custom) & (set(policies) | {"incumbent"}), "custom policy name is reserved")
        policies.update(custom)
    require(all(a in policies and (b in policies or b == "incumbent") for a, b in args.compare),
            "comparison names must refer to supplied or built-in policies")
    archive_hash, counts, scores, inactive = replay(programs)
    summaries, comparisons = score_policies(decisions, policies, scores, inactive, args.compare, args.details)
    print(json.dumps(dict(header, fixed=counts, verified_jetcheck_sha256=archive_hash,
                          policies=summaries, comparisons=comparisons), allow_nan=False))


if __name__ == "__main__":
    main()
