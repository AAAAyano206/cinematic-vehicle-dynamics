"""Audit archived CPU and GPU evidence without fitting models or running physics."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np


D = Path(__file__).resolve().parent
F = D.parent / "2026-12-30-frontier" / "results"
RESULTS = D / "results"
ARMS = ("full", "noquery", "nofit", "double", "reset", "plain")


def require(condition, label):
    if not condition:
        raise ValueError(label)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def digest(root, filename):
    return sha((root / filename).read_bytes())


def lock_source(filename, expected, output):
    key = f"{filename}@{expected[:12]}"
    if key in output["sources"]:
        return
    actual = digest(D, filename)
    entry = {"expected": expected, "workspace": actual, "match": None}
    output["sources"][key] = entry
    if actual == expected:
        entry["match"] = "workspace"
        return
    history = subprocess.run(
        ["git", "-C", str(D), "log", "--all", "--format=%H", "--", filename],
        capture_output=True, check=False,
    )
    for commit in history.stdout.decode().splitlines():
        path = f"{commit}:./{filename}"
        blob = subprocess.run(
            ["git", "-C", str(D), "show", path], capture_output=True, check=False,
        )
        if blob.returncode == 0 and sha(blob.stdout) == expected:
            entry["match"] = commit
            return
    output["errors"].append(f"{filename}: no matching source in workspace or available Git history ({expected})")


def arrays(environments):
    x = np.concatenate([row["x"] for row in environments])
    costs = np.concatenate([row["costs"] for row in environments])
    n = len(environments) * 3
    require(x.shape == (n, 8) and np.isfinite(x).all(), "invalid features")
    require(costs.shape == (n, 2) and np.isfinite(costs).all() and (costs > 0).all(),
            "invalid decision costs")
    logged = np.log(costs)
    return x, logged - logged.min(axis=1, keepdims=True)


def batches(grammar):
    active, random = (grammar[key] for key in ("active", "random"))
    require(len(active) == len(random) == 24 and len(grammar["logs"]) == 3, "grammar size")
    require(len({(e["seed"], e["index"]) for e in active}) == 24, "active environment reuse")
    unions = []
    for g, log in enumerate(grammar["logs"]):
        catalog = {e["index"]: e for e in log["pool"]}
        require(log["g"] == g + 1 and len(catalog) == 24, f"generation {g + 1}: original pool")
        union = {}
        for name, selection in (("active", active), ("random", random)):
            group = selection[g * 8:(g + 1) * 8]
            require([e["index"] for e in group] == log[name], f"generation {g + 1}: {name} order")
            require(len({e["index"] for e in group}) == 8, "duplicate environment in batch")
            for e in group:
                index = e["index"]
                require(all(catalog[index][key] == e[key] for key in ("seed", "g", "x")),
                        f"generation {g + 1}: environment {index} differs from pool")
                if index in union:
                    require(union[index]["costs"] == e["costs"], "overlapping costs differ")
                union[index] = e
        unions.append([union[index] for index in sorted(union)])
    require(list(map(len, unions)) == [14, 15, 14], "union sizes")
    require(len({(e["seed"], e["index"]) for pool in unions for e in pool}) == 43,
            "union environment reuse across generations")
    return active, unions


def side(split, x):
    def value(term):
        result = np.ones(len(x))
        for column, center, scale in term["factors"]:
            result *= (x[:, column] - center) / scale
        if "margin" in term:
            margin = term["margin"]
            result *= value(margin["term"]) - margin["threshold"]
        return result

    right = value(split["term"]) > split["threshold"]
    return right if split["right"] else ~right


def predict(model, x):
    if "gates" in model:
        result = np.full(len(x), model["initial"], dtype=int)
        for gate in model["gates"]:
            right = x @ np.asarray(gate["normal"]) > gate["threshold"]
            result[right if gate["right"] else ~right] = gate["action"]
        return result
    if "rules" in model:
        result = np.full(len(x), model["default"], dtype=int)
        for rule in model["rules"]:
            use = side(rule, x)
            if rule["within"] is not None:
                use &= side(rule["within"], x)
            result[use] = rule["action"]
        return result

    kind = model["kind"]
    if kind == "constant":
        return np.full(len(x), model["action"], dtype=int)
    if kind == "stump":
        return np.where(x[:, model["feature"]] <= model["split"], model["left"], 1 - model["left"])
    if kind == "context":
        result = predict(model["fallback"], x)
        for context in model["contexts"]:
            use = x[:, 0] == context["cost"]
            result[use] = predict(context["rule"], x[use])
        return result
    basis = (x - model["center"]) / model["scale"]
    require(kind in ("linear", "rbf"), f"unknown serialized model kind {kind}")
    if kind == "rbf":
        distance = ((basis[:, None, :] - np.asarray(model["anchors"])[None, :, :]) ** 2).sum(axis=2)
        basis = np.exp(-0.5 * distance / model["bandwidth2"])
    return (basis @ model["weights"] + model["offset"] > 0).astype(int)


def action_loss(actions, regret, label):
    require(len(actions) == len(regret) and all(type(a) is int and a in (0, 1) for a in actions),
            f"{label}: invalid actions")
    return regret[np.arange(len(regret)), actions]


def close(actual, expected, label):
    require(np.allclose(actual, expected, atol=1e-12, rtol=1e-12), label)


def score(block, model, x, regret, label):
    loss = action_loss(block["actions"], regret, label)
    require(block["actions"] == predict(model, x).tolist(), f"{label}: serialized prediction")
    close([block["mean"], block["tail"]], [loss.mean(), loss.max()], f"{label}: regret")
    require(block["bad"] == np.count_nonzero(loss), f"{label}: bad row count")
    return block["mean"]


def select(pool, votes, g):
    uncertainty = np.var(votes, axis=0).reshape(-1, 3).sum(axis=1)
    jitter = np.random.default_rng(730 + g).random(len(pool))
    order = np.lexsort((jitter, -uncertainty))
    positions = np.r_[order[:4], np.random.default_rng(482 + g).choice(order[4:], 4, replace=False)]
    return [pool[i]["index"] for i in positions]


def check_model(model, train, label):
    if "environments" in model:
        require(model["environments"] == len(train), f"{label}: model environment count")
    x, regret = arrays(train)
    return sha(np.column_stack((x, regret)).astype("<f8").tobytes())


def check_union(name, active, unions, threshold, grammar_hash, output):
    file = RESULTS / f"{name}.json"
    batch = read(file)
    require(batch["grammar_sha256"] == grammar_hash, f"{name}: grammar lock")
    require(set(batch["code"]) == {f"{name}.py", "simple.py", "critic.py", "loop.py"},
            f"{name}: source coverage")
    for filename, expected in batch["code"].items():
        lock_source(filename, expected, output)
    require(len(batch["records"]) == 3, f"{name}: number of generations")
    require(set(batch["policies"]) == {f"{name}{arm}{g}" for g in (1, 2, 3) for arm in ARMS},
            f"{name}: fixed policy ledger")
    prior = None
    seen = {arm: [] for arm in ARMS}
    fixed_x, _ = arrays(active)
    summary = []
    for g, (pool, record) in enumerate(zip(unions, batch["records"])):
        x, _ = arrays(pool)
        heuristic = (x[:, 0] < threshold).astype(int)
        votes = [heuristic, np.ones(len(x))]
        static = select(pool, votes, g)
        adaptive = select(pool, votes + [predict(prior, x)], g) if prior is not None else static
        lookup = {e["index"]: e for e in pool}
        fixed_ids = {(e["seed"], e["index"]) for e in active}
        require(set(record["arms"]) == set(ARMS), f"{name}: arm coverage")
        generation = {}
        for arm, trial in record["arms"].items():
            label = f"{name}{arm}{g + 1}"
            indices = adaptive if arm in ("full", "nofit") else static
            require(trial["indices"] == indices, f"{label}: selection")
            sampled = [lookup[i] for i in indices]
            seen[arm].extend(sampled)
            train = sampled if arm == "reset" else seen[arm]
            model = trial["model"]
            fingerprint = check_model(model, train, label)
            require(batch["policies"][label] == predict(model, fixed_x).tolist(),
                    f"{label}: fixed action ledger")
            entry = {"train": len(train), "train_xr_f64_sha256": fingerprint,
                     "fixed_active_overlap": sum((e["seed"], e["index"]) in fixed_ids for e in train)}
            if g < 2:
                test_x, test_regret = arrays(unions[g + 1])
                entry["forward"] = score(trial["forward"], model, test_x, test_regret, label)
            else:
                require(trial["forward"] == {}, f"{label}: unexpected terminal test")
            generation[arm] = entry
        prior = record["arms"]["full"]["model"]
        summary.append(generation)
    output["union"][name] = summary


def check_prefix(name, active, grammar_hash, output):
    batch = read(RESULTS / f"{name}-prefix.json")
    require(batch["source"] == grammar_hash, f"{name} prefix: grammar lock")
    lock_source("active.py", batch["runner"], output)
    lock_source(f"{name}.py", batch["code"], output)
    require(len(batch["logs"]) == 3, f"{name} prefix: number of generations")
    summary = []
    for g, generation in enumerate(batch["logs"], start=1):
        prefix = active[:8 * g]
        x, regret = arrays(prefix)
        require(set(generation) == {"full", "cut", "reset"}, f"{name} prefix: arm coverage")
        checked = {}
        for arm, trial in generation.items():
            label = f"{name} prefix {g} {arm}"
            train = prefix[-8:] if arm == "reset" else prefix
            model = trial["model"]
            entry = {"train": len(train), "train_xr_f64_sha256": check_model(model, train, label),
                     "fit": score(trial["fit"], model, x, regret, label)}
            if g < 3:
                test_x, test_regret = arrays(active[8 * g:8 * (g + 1)])
                entry["next"] = score(trial["next"], model, test_x, test_regret, label)
            else:
                require("next" not in trial, f"{label}: unexpected terminal test")
            checked[arm] = entry
        summary.append(checked)
    output["prefix"][name] = summary


def check_physical(name, active, grammar_hash, output):
    cpu = RESULTS / f"{name}.json"
    archive = read(RESULTS / f"{name}-physical.json")
    require(archive["source"] == sha(cpu.read_bytes()) and archive["grammar_sha256"] == grammar_hash,
            f"{name} physical: upstream lock")
    lock_source("regression.py", archive["bridge"], output)
    require(archive["verified_jetcheck_sha256"] == digest(F, "jetcheck.json"),
            f"{name} physical: fixed witness lock")
    require([archive[key] for key in ("active_environments", "decisions", "training_prefixes",
                                      "selected_program_bank")] == [24, 72, [8, 16, 24], 20],
            f"{name} physical: coverage")
    require(archive["action_encoding"] == {"0": "measurement branch", "1": "parent correction branch"}
            and archive["fixed"] == {"packages": 24, "probes": 7200, "queries": 3072, "grids": 96},
            f"{name} physical: encoding or fixed coverage")
    actions = read(cpu)["policies"]
    _, regret = arrays(active)
    for label, policy in actions.items():
        loss = action_loss(policy, regret, label)
        stats = archive["policies"][label]
        require(stats["action_one"] == sum(policy), f"{label}: physical action count")
        close([stats["mean_development_regret"], stats["worst_development_regret"]],
              [loss.mean(), loss.max()], f"{label}: physical development regret")

    expected_pairs = {(f"{name}full{g}", f"{name}{alt}{g}")
                      for g in (1, 2, 3) for alt in ARMS[1:]}
    expected_pairs.update((f"{name}full{g}", f"{name}full{g - 1}") for g in (2, 3))
    comparisons = archive["comparisons"]
    require(len(comparisons) == 17 and
            {(r["policy"], r["reference"]) for r in comparisons} == expected_pairs,
            f"{name} physical: comparison coverage")
    for row in comparisons:
        different = row["different_programs"]
        choices = zip(actions[row["policy"]], actions[row["reference"]])
        require(0 <= different <= sum(a != b for a, b in choices),
                f"{name} physical: changed program count")
        for key in ("decisions_with_query_harm", "decisions_with_probe_harm",
                    "decisions_with_any_strict_grid", "decisions_passing_pair_gate"):
            require(0 <= row[key] <= different, f"{name} physical: {key}")
    output["physical"][name] = {"verified_policies": len(actions), "comparisons": comparisons}


def check_gpu(active, raw_dir, output):
    archive = read(RESULTS / "gpu.json")
    require([row["seed"] for row in archive] == list(range(401, 413)), "GPU seed coverage")
    stripped = [{"x": e["x"], "costs": e["costs"]} for e in active]
    data_hash = sha(json.dumps(stripped).encode())
    train_file = raw_dir / "train.json"
    if train_file.is_file():
        require(sha(train_file.read_bytes()) == data_hash, "GPU original input lock")
    arms = ("inherit", "scratch", "reset")
    paired = {arm: [] for arm in arms}
    raw_count = 0
    for seed in archive:
        label = f"GPU seed {seed['seed']}"
        require(seed["data"] == data_hash and seed["steps"] == 1440, f"{label}: input or step count")
        lock_source("neural.py", seed["code"], output)
        receipt = raw_dir / f"{seed['seed']}.json"
        if receipt.is_file():
            require(read(receipt) == seed, f"{label}: aggregate differs from original")
            raw_count += 1
        rows = seed["rows"]
        require([(r["arm"], r["g"]) for r in rows] == [(arm, g) for arm in arms for g in (1, 2)],
                f"{label}: arm coverage")
        for row in rows:
            g = row["g"]
            _, regret = arrays(active[8 * g:8 * (g + 1)])
            loss = action_loss(row["actions"], regret.astype(np.float32), label)
            require(np.array_equal(loss, row["loss"]), f"{label}: row regret")
            require(np.isclose(row["average"], loss.mean(), atol=1e-7, rtol=1e-6)
                    and row["worst"] == float(loss.max()), f"{label}: aggregate regret")
            require(re.fullmatch(r"[0-9a-f]{64}", row["weights"]), f"{label}: weight digest format")
            if g == 2:
                paired[row["arm"]].append(row["average"])
        require(all(rows[i]["weights"] == rows[0]["weights"] and rows[i]["actions"] == rows[0]["actions"]
                    for i in (2, 4)), f"{label}: first-generation equality")
    output["gpu"] = {
        "raw_seed_receipts": raw_count, "raw_training_file": train_file.is_file(),
        "input_sha256": data_hash, "generation_2_mean": {arm: float(np.mean(v)) for arm, v in paired.items()},
        "inherit_vs_scratch": {label: sum(compare(a, b) for a, b in
                                         zip(paired["inherit"], paired["scratch"]))
                               for label, compare in (("less", float.__lt__), ("tie", float.__eq__),
                                                      ("greater", float.__gt__))},
        "steps": sum(run["steps"] for run in archive),
        "sum_seed_seconds": sum(run["seconds"] for run in archive),
    }


def check_growth_locks(name, output):
    path = RESULTS / f"{name}.json"
    archive = read(path)
    fixed = read(RESULTS / f"{name}-fixed.json")
    lock_source(f"{name}.py", archive["code"], output)
    lock_source("grow.py", archive["runner"], output)
    lock_source("solvercheck.py", fixed["clock"], output)
    require(fixed["parent"] == sha(path.read_bytes()) and fixed["frozen"] == digest(F, "jetcheck.json"),
            f"{name} growth: fixed replay locks")
    deployed = archive["deployed"]
    require(len(deployed) == 16 and set(deployed.values()) <= archive["programs"].keys(),
            f"{name} growth: deployment coverage")
    output["growth_locks"][name] = {
        "archive_sha256": fixed["parent"],
        "full_kept_parent": [deployed[f"full{g}"] == deployed[prior]
                             for g, prior in enumerate(("start", "full1", "full2"), 1)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=D.parents[1] / ".runtime" / "kernel")
    args = parser.parse_args()
    output = {"errors": [], "sources": {}, "union": {}, "prefix": {}, "physical": {},
              "growth_locks": {}, "gpu": {}}

    def audit(label, operation, *inputs):
        try:
            operation(*inputs, output)
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            output["errors"].append(f"{label}: {exc}")

    grammar_path = F / "grammar.json"
    grammar_hash = sha(grammar_path.read_bytes())
    grammar = read(grammar_path)
    require(grammar["code"] == digest(F.parent, "grammar.py"), "Frontier grammar.py lock")
    active, unions = batches(grammar)
    methods = ["invent", "revised"]
    if (RESULTS / "margin.json").is_file():
        methods.append("margin")
    for name in methods:
        audit(f"{name} union", check_union, name, active, unions, grammar["original"]["threshold"], grammar_hash)
        audit(f"{name} physical", check_physical, name, active, grammar_hash)
    for name in (*methods, "simple"):
        audit(f"{name} prefix", check_prefix, name, active, grammar_hash)
    for name in ("propose", "geometry"):
        if (RESULTS / f"{name}.json").is_file():
            audit(f"{name} growth locks", check_growth_locks, name)
    audit("GPU", check_gpu, active, args.raw_dir)
    print(json.dumps(output, indent=2, allow_nan=False))
    return bool(output["errors"])


if __name__ == "__main__":
    raise SystemExit(main())
