"""Repair executable rules using only the development feedback from the caller."""

import ast
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


HZ = 4800
STEPS = 1536
FIELDS = ("q", "v", "f")
UNITS = np.array([0.1, 1.0, 1000.0, 1.0, 10.0])
RESEARCH = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=None)
def _functions(path, names):
    """Load numerical functions only; the original entry points read other archives."""
    tree = ast.parse(path.read_text(), filename=str(path))
    definitions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    selected = ast.Module(body=[definitions[name] for name in names], type_ignores=[])
    scope = {"np": np, "hz": HZ, "HZ": HZ}
    exec(compile(selected, str(path), "exec"), scope)
    return tuple(scope[name] for name in names)


def _runner():
    path = RESEARCH / "2026-12-30-switching" / "switch.py"
    return _functions(path, ("integrate",))[0]


def _frontier_jet():
    path = RESEARCH / "2026-12-30-frontier" / "jet.py"
    return _functions(path, ("vector", "jet"))[1]


def _digest(model):
    raw = json.dumps(model, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _validate(parent, x, reference, budget):
    if type(budget) is not int or not 2 <= budget <= 6:
        raise ValueError("budget must be an integer from 2 to 6, including the parent")
    terms = np.asarray(parent["terms"], dtype=float)
    weights = np.asarray(parent["weights"], dtype=float)
    force = np.asarray(parent["force"], dtype=float)
    delay = parent["d"]
    if (parent["gate"] != "force" or type(delay) is not int or not 1 <= delay <= STEPS
            or terms.ndim != 2 or terms.shape[1] != 2 or not len(terms)
            or np.any(terms[:, 1] <= 0) or weights.shape != (len(terms) + 2,)
            or force.shape != (4,) or not np.isfinite(terms).all()
            or not np.isfinite(weights).all() or not np.isfinite(force).all()
            or not np.isfinite([parent[name] for name in ("beta", "on", "off")]).all()):
        raise ValueError("expected a finite 4800 Hz PSI force-gated tanh equation")
    if (x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all()
            or np.any((x[:, :2] < 0.68) | (x[:, :2] > 1.32))
            or np.any((x[:, 2] < 0) | (x[:, 2] > 1))):
        raise ValueError("expected development inputs with material scales in [0.68, 1.32]")
    for key in FIELDS:
        shape = (len(x), STEPS + (key != "f"))
        if reference[key].shape != shape or not np.isfinite(reference[key]).all():
            raise ValueError(f"invalid development reference {key!r}, expected {shape}")
    if np.any(reference["q"][:, 0] != 0) or not np.array_equal(reference["v"][:, 0], 10 * x[:, 2]):
        raise ValueError("development traces must start from the supplied initial state")


def _shapes(q):
    centers = np.unique(np.quantile(q, (0.1, 0.3, 0.5, 0.7, 0.9)))
    span = max(float(centers[-1] - centers[0]), 0.02)
    shapes = []
    for center in centers:
        for width in (0.12 * span, 0.30 * span):
            shapes.append(((float(center), width, 1.0),))
        width = 0.10 * span
        shapes.append(((float(center) - width, width, 1.0),
                       (float(center) + width, width, -1.0)))
    return shapes


def _feature(q, shape):
    return sum(sign * np.tanh((q - center) / width) for center, width, sign in shape)


def _parent_forcing(parent, base):
    position = base["q"][:, :-1]
    coefficients = [np.ones_like(position), base["v"][:, :-1]]
    geometry = []
    for (center, width), strength in zip(parent["terms"], parent["weights"][2:]):
        offset = (position - center) / width
        column = np.tanh(offset)
        slope = strength * (1 - column ** 2) / width
        coefficients.append(column)
        geometry.extend((-slope, -slope * offset))
    return coefficients + geometry


def _propagate(parent, x, base, forcing):
    """Derivative at zero new weight, along the parent's realized event branches."""
    q, v, f = (base[key] for key in FIELDS)
    dq = np.zeros(q.shape + (forcing.shape[-1],))
    dv = np.zeros_like(dq)
    df = np.empty(forcing.shape)
    memory = np.zeros((parent["d"], len(x), forcing.shape[-1]))
    stiffness, damping = x[:, :2].T
    c, e, h, g = parent["force"]
    weights = parent["weights"]
    slope = np.zeros_like(f)
    for (center, width), strength in zip(parent["terms"], weights[2:]):
        term = np.tanh((q[:, :-1] - center) / width)
        slope += strength * (1 - term ** 2) / width
    for step in range(STEPS):
        dp, ds = dq[:, step], dv[:, step]
        slot = memory[step % len(memory)]
        loaded = (f[:, step] > 0)[:, None]
        force_delta = (stiffness * (c + 2 * e * q[:, step]))[:, None] * dp
        force_delta += damping[:, None] * (h * ds + g * slot)
        df[:, step] = np.where(loaded, force_delta, 0.0)
        slot[:] = np.where(loaded, ds + parent["on"] * slot, parent["off"] * slot)
        da = weights[1] * ds + parent["beta"] * df[:, step] + slope[:, step, None] * dp
        dv[:, step + 1] = ds + (da + forcing[:, step]) / HZ
        dq[:, step + 1] = dp + dv[:, step + 1] / HZ
    return {"q": dq, "v": dv, "f": df}


def _scores(states, reference):
    rmse = [np.sqrt(np.mean((states[key] - reference[key]) ** 2, axis=1)) for key in FIELDS]
    direction = np.sign(states["v"][:, -1]) != np.sign(reference["v"][:, -1])
    energy = 0.5 * np.mean(abs(states["v"] ** 2 - reference["v"] ** 2), axis=1)
    return np.column_stack([*rmse, direction, energy])


def _exceeded(states):
    acc = abs(np.diff(states["v"], axis=1)) * HZ
    return int(np.any((acc > 100_000) | (states["f"] > 1_000_000), axis=1).sum())


def _proposals(parent, x, base, reference, existing, parent_scores):
    q = base["q"][:, :-1]
    shapes = _shapes(q)
    old_terms = {tuple(term) for term in parent["terms"]}
    shapes = [shape for shape in shapes if all(
        (center, width) not in old_terms for center, width, _ in shape)]
    if not shapes:
        return [], 0
    forces = [_feature(q, shape) for shape in shapes]
    if existing is None:
        old_forcing = _parent_forcing(parent, base)
        combined = _propagate(parent, x, base, np.stack([*old_forcing, *forces], axis=-1))
    else:
        new = _propagate(parent, x, base, np.stack(forces, axis=-1))
        combined = {key: np.concatenate([existing[key], new[key]], axis=-1) for key in FIELDS}
    if not all(np.isfinite(combined[key]).all() for key in FIELDS):
        return [], 0
    weights = np.asarray(parent["weights"])
    terms = np.asarray(parent["terms"])
    n_weights = len(weights)
    n_old = n_weights + terms.size
    # Compress full Jacobians into a shared normal system once per parent.
    gram = np.zeros((n_old + len(shapes), n_old + len(shapes)))
    rhs = np.zeros(n_old + len(shapes))
    for key, unit in zip(FIELDS, UNITS):
        scale = unit * np.sqrt(base[key].size)
        block = combined[key].reshape(base[key].size, -1) / scale
        gram += block.T @ block
        rhs += block.T @ ((reference[key] - base[key]).ravel() / scale)
    bounds = np.array([30.0, 1.0, *([40.0] * len(terms)), *([0.05, 0.02] * len(terms)), 40.0])
    found = {}
    for index, shape in enumerate(shapes):
        keep = [*range(n_old), n_old + index]
        part = gram[np.ix_(keep, keep)]
        normal = np.sqrt(np.maximum(np.diag(part), 1e-24))
        scaled = part / np.outer(normal, normal)
        step = np.linalg.solve(scaled + 1e-6 * np.eye(len(keep)), rhs[keep] / normal) / normal
        step /= max(1.0, float(np.max(abs(step) / bounds)))
        width_step = step[n_weights + 1:n_old:2]
        shrink = width_step < 0
        if np.any(shrink):
            step *= min(1.0, float(np.min(-0.5 * terms[shrink, 1] / width_step[shrink])))
        for fraction in (1.0, 0.5, 0.25):
            update = step * fraction
            if abs(update[-1]) <= 1e-12:
                continue
            model = dict(parent, terms=(terms + update[n_weights:n_old].reshape(-1, 2)).tolist() +
                         [[center, width] for center, width, _ in shape],
                         weights=(weights + update[:n_weights]).tolist() +
                         [float(sign * update[-1]) for _, _, sign in shape])
            predicted = {key: base[key] + combined[key][..., keep] @ update for key in FIELDS}
            error = _scores(predicted, reference)
            harm = int((error > parent_scores).any(axis=1).sum())
            cost = float(np.mean(error / UNITS))
            found[_digest(model)] = ((harm, cost), model, shape, fraction)
    return sorted(found.values(), key=lambda row: row[0]), len(found)


def _propose_physics(parent, x, reference, budget):
    """Return JSON candidates and the guarded winner, including a parent fallback."""
    x = np.asarray(x, dtype=float)
    reference = {key: np.asarray(reference[key], dtype=float) for key in FIELDS}
    _validate(parent, x, reference, budget)
    run = _runner()
    if len(parent["terms"]) == 1:
        base, existing = _frontier_jet()(parent, x)
    else:
        base = run(parent, x)[0]
        existing = None
    if not all(np.isfinite(base[key]).all() for key in FIELDS) or _exceeded(base):
        raise ValueError("development parent must have finite, non-exceeding trajectories")

    parent_scores = _scores(base, reference)
    parent_cost = float(np.mean(parent_scores / UNITS))
    proposals, screened = _proposals(parent, x, base, reference, existing, parent_scores)
    winner, winner_cost = parent, parent_cost
    trials = []
    for rank, model, shape, fraction in proposals[:budget - 1]:
        trial = {"digest": _digest(model), "model": model, "shape": [list(term) for term in shape],
                 "step_fraction": fraction, "proxy_harmed": rank[0], "proxy_cost": rank[1]}
        try:
            result = run(model, x)[0]
        except (AssertionError, FloatingPointError):
            trial.update(status="nonfinite", admitted=False)
        else:
            if not all(np.isfinite(result[key]).all() for key in FIELDS):
                trial.update(status="nonfinite", admitted=False)
            else:
                exceeded = _exceeded(result)
                errors = _scores(result, reference)
                harmed = np.flatnonzero((errors > parent_scores).any(axis=1)).tolist()
                cost = float(np.mean(errors / UNITS))
                admitted = exceeded == 0 and not harmed and cost < parent_cost
                switches = int(((result["f"] > 0) != (base["f"] > 0)).any(axis=1).sum())
                trial.update(status="evaluated", exceeded=exceeded, harmed=harmed, cost=cost,
                             branch_changed=switches, admitted=admitted)
                if admitted and cost < winner_cost:
                    winner, winner_cost = model, cost
        trials.append(trial)
    return {"parent_digest": _digest(parent), "parent_cost": parent_cost, "winner": winner,
            "winner_digest": _digest(winner), "winner_cost": winner_cost, "trials": trials,
            "screened": screened, "rollouts": 1 + len(trials)}


def _initial_rule():
    return {"initial": {"term": 0, "threshold": -5.965688809917358, "sign": -1},
            "patches": []}


def _term(term, x):
    if isinstance(term, int):
        return x[:, term]
    op, left, right = term
    lhs, rhs = _term(left, x), _term(right, x)
    return {"add": np.add, "sub": np.subtract, "mul": np.multiply}[op](lhs, rhs)


def _condition(rule, x):
    z = _term(rule["term"], x)
    if rule["sign"] == 1:
        return z > rule["threshold"]
    return z < rule["threshold"]


def predict(model, X):
    """Execute a decision program on eight raw features."""
    x = np.asarray(X, dtype=float)
    if x.ndim != 2 or x.shape[1] != 8 or not np.isfinite(x).all():
        raise ValueError("expected eight finite raw features per row")
    if "initial" not in model:
        return _condition(model.get("rule", model), x).astype(int)
    decisions = _condition(model["initial"], x).astype(int)
    for patch in model["patches"]:
        cut = _term(patch["term"], x) <= patch["threshold"]
        decisions[cut if patch["side"] == "left" else ~cut] = patch["action"]
    return decisions


def _grammar_terms():
    yield from range(8)
    for left in range(8):
        for right in range(left + 1, 8):
            for op in ("add", "sub", "mul"):
                yield [op, left, right]


def _grammar_patches(x, regrets, decisions, costs):
    """Screen threshold splits by their additive, per-row regret change."""
    rows = np.arange(len(x))
    groups = rows // 3
    gain = regrets[rows, 1 - decisions] - costs
    found = {}
    for term in _grammar_terms():
        values = _term(term, x)
        if not np.isfinite(values).all():
            continue
        order = np.argsort(values, kind="stable")
        sorted_values = values[order]
        for boundary in np.flatnonzero(sorted_values[:-1] < sorted_values[1:]) + 1:
            threshold = float(sorted_values[boundary - 1])
            for side, selected in (("left", order[:boundary]), ("right", order[boundary:])):
                for action in (0, 1):
                    flips = selected[decisions[selected] != action]
                    improved = flips[gain[flips] < 0]
                    if not len(improved):
                        continue
                    harmed = flips[gain[flips] > 0]
                    support = len(np.unique(groups[improved]))
                    rank = (len(harmed), support < 2, float(gain[flips].mean()) * len(flips),
                            -support, isinstance(term, list))
                    patch = dict(term=term, threshold=threshold, side=side, action=action)
                    key = np.sort(flips).tobytes()
                    if key not in found or rank < found[key][0]:
                        found[key] = rank, patch
    return sorted(found.values(), key=lambda item: item[0])


def _propose_grammar(parent, x, reference, budget):
    if type(budget) is not int or not 2 <= budget <= 6:
        raise ValueError("budget must be an integer from 2 to 6, including the parent")
    regrets = np.asarray(reference, dtype=float)
    if (x.ndim != 2 or x.shape[1] != 8 or len(x) not in (24, 48, 72)
            or regrets.shape != (len(x), 2) or not np.isfinite(regrets).all()
            or np.any(regrets < 0) or np.any(regrets.min(axis=1) != 0)):
        raise ValueError("expected 8, 16 or 24 three-row environments and two log regrets per row")
    if parent is None:
        parent = _initial_rule()
    rows = np.arange(len(x))
    parent_decisions = predict(parent, x)
    parent_scores = regrets[rows, parent_decisions]
    parent_cost = float(parent_scores.mean())
    if "initial" in parent:
        initial, patches = parent["initial"], parent["patches"]
    else:
        initial, patches = parent.get("rule", parent), []
    proposals = _grammar_patches(x, regrets, parent_decisions, parent_scores)
    winner, winner_cost = parent, parent_cost
    trials = []
    for _, patch in proposals[:budget - 1]:
        model = dict(initial=initial, patches=[*patches, patch])
        scores = regrets[rows, predict(model, x)]
        cost = float(scores.mean())
        harmed = np.flatnonzero(scores > parent_scores)
        supported = np.unique(rows[scores < parent_scores] // 3)
        admitted = not len(harmed) and len(supported) >= 2 and cost < parent_cost
        trials.append(dict(model=model, digest=_digest(model), cost=cost,
                           harmed=harmed.tolist(), supported=supported.tolist(),
                           admitted=admitted))
        if admitted and cost < winner_cost:
            winner, winner_cost = model, cost
    return dict(parent_digest=_digest(parent), parent_cost=parent_cost, winner=winner,
                winner_digest=_digest(winner), winner_cost=winner_cost, trials=trials,
                screened=len(proposals), rollouts=1 + len(trials))


def propose(parent, x, reference, *, budget=6):
    """Return the JSON receipt for physics rollouts or grammar evaluations."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 2 and x.shape[1] == 8:
        return _propose_grammar(parent, x, reference, budget)
    return _propose_physics(parent, x, reference, budget)


def fit(X, R, prior=None):
    """Fit the next grammar program for the active-prefix runner."""
    return propose(prior, X, R)["winner"]
