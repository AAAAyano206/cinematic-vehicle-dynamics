"""Synthesize scoped decision rules by comparing thresholds and interactions."""

import numpy as np


FEATURES = 8
GROUP_SIZE = 3
VERSION = "scoped-interaction-1"
EPSILON = 1e-12


def _features(X):
    x = np.asarray(X, dtype=float)
    if x.ndim != 2 or x.shape[1] != FEATURES or not np.isfinite(x).all():
        raise ValueError("X must be a finite (n, 8) array")
    return x


def _value(term, x):
    value = np.ones(len(x))
    for column, center, scale in term["factors"]:
        value *= (x[:, column] - center) / scale
    if "margin" in term:
        source = term["margin"]
        value *= _value(source["term"], x) - source["threshold"]
    return value


def _side(split, x):
    right = _value(split["term"], x) > split["threshold"]
    return right if split["right"] else ~right


def predict(model, X):
    """Return the action of the last applicable rule for each row."""
    x = _features(X)
    result = np.full(len(x), model["default"], dtype=np.int8)
    for rule in model["rules"]:
        use = _side(rule, x)
        if rule["within"] is not None:
            use &= _side(rule["within"], x)
        result[use] = rule["action"]
    return result


def _library(x, pivot=None):
    centers = x.mean(axis=0)
    scales = x.std(axis=0)
    scales[scales < EPSILON] = 1.0
    factors = [(col, float(centers[col]), float(scales[col])) for col in range(FEATURES)]
    raw = [{"factors": [factor]} for factor in factors]
    products = [
        {"factors": [factors[i], factors[j]]}
        for i in range(FEATURES)
        for j in range(i + 1, FEATURES)
    ]
    historical = []
    if pivot is not None:
        # Lift an earlier raw split into a new pre-decision interaction. The
        # pivot stays raw, so expression depth cannot grow with generations.
        historical = [{"factors": [factor], "margin": pivot} for factor in factors]
    return raw, products, historical


def _spans_groups(changes, groups):
    first = np.minimum.accumulate(np.where(changes, groups, groups.max() + 1), axis=1)
    last = np.maximum.accumulate(np.where(changes, groups, -1), axis=1)
    return first < last


def _search(x, regrets, groups, base, terms, scope, stats):
    """Fit one overriding action inside a fixed scope by exact threshold search."""
    valid = np.ones(len(x), dtype=bool) if scope is None else _side(scope, x)
    if np.unique(groups[valid]).size < 2:
        return base, 0.0
    old = predict(base, x)[valid]
    fit_x, fit_r, fit_groups = x[valid], regrets[valid], groups[valid]
    found = fit_r[np.arange(len(old)), old]
    projection = np.stack([_value(term, fit_x) for term in terms])
    order = np.argsort(projection, axis=1, kind="stable")
    values = np.take_along_axis(projection, order, axis=1)
    distinct = values[:, 1:] > values[:, :-1]
    sorted_groups = fit_groups[order]
    best_gain = 0.0
    best = None
    stats["terms"] += len(terms)
    for action in (0, 1):
        flips = old[order] != action
        delta = (found - fit_r[:, action])[order]
        for right in (False, True):
            if right:
                effects = np.cumsum(delta[:, ::-1], axis=1)[:, ::-1][:, 1:]
                support = _spans_groups(flips[:, ::-1], sorted_groups[:, ::-1])
                support = support[:, ::-1][:, 1:]
            else:
                effects = np.cumsum(delta, axis=1)[:, :-1]
                support = _spans_groups(flips, sorted_groups)[:, :-1]
            permitted = distinct & support
            stats["thresholds"] += int(permitted.sum())
            scores = np.where(permitted, effects, -np.inf)
            term_id, gap = np.unravel_index(scores.argmax(), scores.shape)
            if scores[term_id, gap] > best_gain + EPSILON:
                lo, hi = values[term_id, gap : gap + 2]
                middle = 0.5 * lo + 0.5 * hi
                threshold = middle if middle < hi else lo
                best_gain = float(scores[term_id, gap])
                best = {
                    "term": terms[term_id],
                    "threshold": float(threshold),
                    "right": right,
                    "within": scope,
                    "action": action,
                }
    if best is None:
        return base, 0.0
    return {"default": base["default"], "rules": [*base["rules"], best]}, best_gain


def _scoped_edits(x, costs, groups, base, terms, stats):
    if not base["rules"]:
        return base
    split = base["rules"][0]
    scope = {key: split[key] for key in ("term", "threshold", "right")}
    opposite = {**scope, "right": not scope["right"]}
    candidates = [
        _search(x, costs, groups, base, terms, side, stats) for side in (scope, opposite)
    ]
    return max(candidates, key=lambda candidate: candidate[1])[0]


def _candidates(x, costs, groups, history, stats, cold=None):
    raw, products, historical = _library(x, None if history is None else history["pivot"])
    if cold is None:
        constant = {"default": int(costs.sum(axis=0).argmin()), "rules": []}
        baseline = _search(x, costs, groups, constant, raw, None, stats)[0]
        options = {
            "constant": constant,
            "raw_threshold": baseline,
            "product_threshold": _search(x, costs, groups, constant, products, None, stats)[0],
            "raw_within_branch": _scoped_edits(x, costs, groups, baseline, raw, stats),
            "product_within_branch": _scoped_edits(x, costs, groups, baseline, products, stats),
        }
    else:
        options = dict(cold)
        baseline = options["raw_threshold"]
    if history is not None:
        options["prior"] = {"default": history["default"], "rules": history["rules"]}
    if historical:
        options["prior_margin_interaction"] = _scoped_edits(
            x, costs, groups, baseline, historical, stats
        )
        product = options["product_within_branch"]
        options["prior_margin_after_product"] = (
            options["prior_margin_interaction"] if product == baseline
            else _scoped_edits(x, costs, groups, product, historical, stats)
        )
    return options


def _measure(loss, base=None):
    result = {
        "mean_regret": float(loss.mean()),
        "worst_environment_regret": float(loss.mean(axis=1).max()),
        "worst_row_regret": float(loss.max()),
    }
    if base is not None:
        result["worsened_rows"] = int((loss > base + EPSILON).sum())
        result["improved_rows"] = int((base > loss + EPSILON).sum())
    return result


def _complexity(program):
    return len(program["rules"]), sum(
        len(rule["term"]["factors"]) + int("margin" in rule["term"])
        for rule in program["rules"]
    )


def _select(names, score, candidates, reference):
    baseline = score[reference]
    admissible = [
        name for name in names
        if score[name]["mean_regret"] + EPSILON < baseline["mean_regret"]
        and score[name]["worst_environment_regret"] <= baseline["worst_environment_regret"] + EPSILON
        and score[name]["worst_row_regret"] <= baseline["worst_row_regret"] + EPSILON
    ]
    return min(
        admissible,
        key=lambda name: (
            score[name]["mean_regret"], score[name]["worsened_rows"],
            score[name]["worst_environment_regret"], _complexity(candidates[name]),
        ),
        default=reference,
    )


def fit(X, R, prior=None):
    """Fit using only complete three-row environments in the supplied arrays."""
    x = _features(X)
    costs = np.asarray(R, dtype=float)
    if not len(x) or len(x) % GROUP_SIZE:
        raise ValueError("training requires complete three-row environments")
    if costs.shape != (len(x), 2) or not np.isfinite(costs).all():
        raise ValueError("R must be a finite (n, 2) array")
    regrets = costs - costs.min(axis=1, keepdims=True)
    count = len(x) // GROUP_SIZE
    groups = np.arange(len(x)) // GROUP_SIZE
    history = None
    prefix = 0
    if prior is not None and prior.get("version") == VERSION:
        if 0 < prior["environments"] < count:
            prefix = prior["environments"]
            history = prior

    fold_trials = {"terms": 0, "thresholds": 0}
    full_trials = {"terms": 0, "thresholds": 0}
    cold_losses = {}
    warm_losses = {}
    validation_groups = range(count) if count > 1 else ()
    for group in validation_groups:
        held = groups == group
        anchor = history if group >= prefix else None
        candidates = _candidates(x[~held], regrets[~held], groups[~held], anchor, fold_trials)
        for name, candidate in candidates.items():
            actions = predict(candidate, x[held])
            loss = regrets[held][np.arange(GROUP_SIZE), actions]
            if name.startswith("prior"):
                warm_losses.setdefault(name, []).append(loss)
            else:
                cold_losses.setdefault(name, []).append(loss)

    cold = _candidates(x, regrets, groups, None, full_trials)
    cold_scores = {}
    cut = "constant"
    if cold_losses:
        reference = np.asarray(cold_losses["raw_threshold"])
        cold_scores = {
            name: _measure(np.asarray(loss), reference) for name, loss in cold_losses.items()
        }
        cut = _select(cold.keys(), cold_scores, cold, "raw_threshold")

    candidates = cold
    winner = cut
    paired = {}
    if warm_losses:
        candidates = _candidates(x, regrets, groups, history, full_trials, cold)
        reference = np.asarray(cold_losses[cut][prefix:])
        new = {cut: reference, **{name: np.asarray(loss) for name, loss in warm_losses.items()}}
        paired = {name: _measure(loss, reference) for name, loss in new.items()}
        winner = _select(warm_losses.keys(), paired, candidates, cut)
    splits = cold["raw_threshold"]["rules"]
    pivot = {key: splits[0][key] for key in ("term", "threshold")} if splits else None
    return {
        **candidates[winner],
        "version": VERSION,
        "environments": count,
        "family": winner,
        "pivot": pivot,
        "search": {
            "cut_family": cut,
            "cold_grouped_validation": cold_scores,
            "paired_new_environments": paired,
            "inherited_prefix": prefix,
            "candidates": candidates,
            "fold_trials": fold_trials,
            "full_trials": full_trials,
        },
    }
