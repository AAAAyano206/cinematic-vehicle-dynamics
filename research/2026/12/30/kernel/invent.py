"""Cost-sensitive synthesis of small, executable decision programs."""

import numpy as np


FEATURES = 8
ROWS_PER_ENVIRONMENT = 3
MAX_GATES = 3
VERSION = 1


def _features(X):
    x = np.asarray(X, dtype=float)
    if x.ndim != 2 or x.shape[1] != FEATURES or not np.isfinite(x).all():
        raise ValueError("X must be a finite (n, 8) array")
    return x


def predict(model, X):
    """Execute the learned rules in order and return a binary action per row."""
    x = _features(X)
    actions = np.full(len(x), model["initial"], dtype=np.int8)
    for gate in model["gates"]:
        right = x @ np.asarray(gate["normal"]) > gate["threshold"]
        actions[right if gate["right"] else ~right] = gate["action"]
    return actions


def _pool(z, gap, incumbent_regret, scale, gates):
    # Square-root targets damp large margins only when proposing normals.
    signed_margin = np.sign(gap) * np.sqrt(np.abs(gap))
    unresolved = np.sign(gap) * np.sqrt(incumbent_regret)
    gram = z.T @ z / len(z) + 0.25 * np.eye(FEATURES)
    a, b = np.triu_indices(FEATURES, 1)
    det = gram[a, a] * gram[b, b] - gram[a, b] ** 2
    pair_banks = []
    for target in (signed_margin, unresolved):
        moment = z.T @ target / len(z)
        bank = np.zeros((len(a), FEATURES))
        rows = np.arange(len(a))
        bank[rows, a] = (gram[b, b] * moment[a] - gram[a, b] * moment[b]) / det
        bank[rows, b] = (gram[a, a] * moment[b] - gram[a, b] * moment[a]) / det
        pair_banks.append(bank)
    inherited = [np.asarray(gate["normal"]) * scale for gate in gates]
    normals = np.vstack([np.eye(FEATURES), *pair_banks, *inherited])
    norms = np.linalg.norm(normals, axis=1)
    normals = normals[norms > 1e-12] / norms[norms > 1e-12, None]
    lead = np.abs(normals).argmax(axis=1)
    normals *= np.sign(normals[np.arange(len(normals)), lead])[:, None]
    # Keep the first equivalent normal so that raw axes win exact ties.
    _, unique = np.unique(np.round(normals, 10), axis=0, return_index=True)
    return normals[np.sort(unique)]


def _two_environments(flips, group, reverse=False):
    if reverse:
        return _two_environments(flips[:, ::-1], group[:, ::-1])[:, ::-1]
    first = np.minimum.accumulate(np.where(flips, group, group.max() + 1), axis=1)
    last = np.maximum.accumulate(np.where(flips, group, -1), axis=1)
    return first < last


def _extend(x, regrets, groups, base, stats):
    """Generate a new halfspace from the base program's unresolved costs."""
    if len(base["gates"]) >= MAX_GATES or len(x) < 2 * ROWS_PER_ENVIRONMENT:
        return base
    current = predict(base, x)
    chosen = regrets[np.arange(len(x)), current]
    if not np.any(chosen > 0):
        return base
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    z = (x - center) / scale
    normals = _pool(z, regrets[:, 0] - regrets[:, 1], chosen, scale, base["gates"])
    # Score with the same raw-coordinate expression used at prediction time.
    normals = normals / scale
    projections = (x @ normals.T).T
    order = np.argsort(projections, axis=1, kind="stable")
    values = np.take_along_axis(projections, order, axis=1)
    different = values[:, :-1] < values[:, 1:]
    old = current[order]
    group = groups[order]
    stats["normals"] += len(normals)
    best_gain = 0.0
    best = None
    for action in (0, 1):
        delta = (chosen - regrets[:, action])[order]
        left = np.cumsum(delta, axis=1)[:, :-1]
        right = np.cumsum(delta[:, ::-1], axis=1)[:, ::-1][:, 1:]
        flips = old != action
        supported = (
            _two_environments(flips, group)[:, :-1],
            _two_environments(flips, group, reverse=True)[:, 1:],
        )
        for is_right, (gain, support) in enumerate(zip((left, right), supported)):
            possible = different & support
            stats["thresholds"] += int(possible.sum())
            scores = np.where(possible, gain, -np.inf)
            normal_id, split = np.unravel_index(np.argmax(scores), scores.shape)
            if scores[normal_id, split] > best_gain + 1e-12:
                lo, hi = values[normal_id, split : split + 2]
                threshold = 0.5 * lo + 0.5 * hi
                if threshold >= hi:  # Adjacent floating-point values have no midpoint.
                    threshold = lo
                best_gain = scores[normal_id, split]
                best = {
                    "normal": normals[normal_id].tolist(),
                    "threshold": float(threshold),
                    "right": bool(is_right),
                    "action": action,
                }
    if best is None:
        return base
    return {"initial": base["initial"], "gates": [*base["gates"], best]}


def _families(x, regrets, groups, ancestor, stats):
    base = {"initial": int(np.argmin(regrets.sum(axis=0))), "gates": []}
    result = {"constant": base}
    first = _extend(x, regrets, groups, base, stats)
    result["one_gate"] = first
    result["two_gates"] = (
        _extend(x, regrets, groups, first, stats) if first is not base else base
    )
    if ancestor is not None:
        result["prior"] = ancestor
        result["prior_edit"] = (
            first if ancestor == base else _extend(x, regrets, groups, ancestor, stats)
        )
    return result


def fit(X, R, prior=None):
    """Fit on cumulative complete environments, three adjacent rows per group.

    A compatible prior must have been fitted on a strictly earlier prefix.
    Only new environments validate inherited programs. The same folds compare
    the cold alternatives, and all proposed gates are rebuilt inside the folds.
    """
    x = _features(X)
    costs = np.asarray(R, dtype=float)
    if not len(x) or len(x) % ROWS_PER_ENVIRONMENT:
        raise ValueError("training requires complete three-row environments")
    if costs.shape != (len(x), 2) or not np.isfinite(costs).all():
        raise ValueError("R must be a finite (n, 2) array")
    regrets = costs - costs.min(axis=1, keepdims=True)
    groups = np.arange(len(x)) // ROWS_PER_ENVIRONMENT
    count = len(x) // ROWS_PER_ENVIRONMENT
    ancestor = None
    first_fold = 0
    if prior is not None:
        if prior.get("version") != VERSION:
            raise ValueError("prior must come from this version of fit")
        if 0 < prior["environments"] < count:
            first_fold = prior["environments"]
            ancestor = {
                "initial": prior["initial"],
                "gates": [
                    {**gate, "normal": list(gate["normal"])} for gate in prior["gates"]
                ],
            }

    stats = {"normals": 0, "thresholds": 0}
    validation = {}
    validation_groups = range(first_fold, count) if count > 1 else ()
    for group in validation_groups:
        held = groups == group
        families = _families(x[~held], regrets[~held], groups[~held], ancestor, stats)
        for name, rule in families.items():
            actions = predict(rule, x[held])
            loss = regrets[held][np.arange(ROWS_PER_ENVIRONMENT), actions]
            validation.setdefault(name, []).append(float(loss.mean()))

    final_search = {"normals": 0, "thresholds": 0}
    families = _families(x, regrets, groups, ancestor, final_search)
    scores = {
        name: {
            "mean": float(np.mean(losses)),
            "worst_environment": max(losses),
            "risk": float(np.mean(losses) + 0.25 * max(losses)),
        }
        for name, losses in validation.items()
    }
    def rank(name):
        return scores[name]["risk"], len(families[name]["gates"])

    winner = min(scores, key=rank) if scores else "constant"
    return {
        **families[winner],
        "version": VERSION,
        "environments": count,
        "family": winner,
        "search": {
            "validation_environments": count - first_fold if count > 1 else 0,
            "inherited_prefix": first_fold,
            "validation": scores,
            "candidates": families,
            "fold_trials": stats,
            "full_trials": final_search,
        },
    }
