"""Training-only diagnostics for a binary decision rule and its cut control."""

import numpy as np


FEATURES = (
    "log_parent_cost",
    "log_candidate_residual_norm",
    "log_parent_residual_norm",
    "log_parent_to_candidate_residual_ratio",
    "log_parameter_distance",
    "log_residual_group_mean_spread",
    "log_residual_group_norm_spread",
    "log_weight_distance",
)
ROWS_PER_ENVIRONMENT = 3
MAX_WITNESSES = 4


def _actions(value, n, name):
    arr = np.asarray(value)
    if arr.shape != (n,) or not np.isin(arr, (0, 1)).all():
        raise ValueError(f"{name} must be a length-{n} vector of 0/1 actions")
    return arr.astype(int)


def _metrics(regret):
    environments = regret.reshape(-1, ROWS_PER_ENVIRONMENT).mean(axis=1)
    return {
        "mean_regret": float(environments.mean()),
        "worst_environment_regret": float(environments.max()),
        "worst_row_regret": float(regret.max()),
        "mistakes": int(np.count_nonzero(regret > 0)),
    }


def _stump(train_x, regret, test_x):
    """Fit one raw-feature threshold, including constant-action endpoints."""
    order = np.argsort(train_x, kind="stable")
    x = train_x[order]
    cuts = np.r_[0, np.flatnonzero(x[:-1] < x[1:]) + 1, len(x)]
    prefix = np.vstack((np.zeros(2), regret[order].cumsum(axis=0)))
    left = prefix[cuts]
    right = prefix[-1] - left
    loss = left + right[:, ::-1]
    location, action = np.unravel_index(loss.argmin(), loss.shape)
    split = cuts[location]
    if split == 0:
        return np.full(len(test_x), 1 - action, dtype=int)
    if split == len(x):
        return np.full(len(test_x), action, dtype=int)
    lower, upper = x[split - 1], x[split]
    midpoint = lower / 2 + upper / 2
    # When the midpoint rounds to the lower endpoint, the upper one still splits the pair.
    threshold = upper if midpoint <= lower else midpoint
    return np.where(test_x < threshold, action, 1 - action)


def _feature_probes(X, R, environment_id):
    if len(X) == ROWS_PER_ENVIRONMENT:
        return []
    probes = []
    for feature, name in enumerate(FEATURES):
        chosen = np.empty(len(X), dtype=int)
        for environment in np.unique(environment_id):
            test = environment_id == environment
            chosen[test] = _stump(X[~test, feature], R[~test], X[test, feature])
        probes.append({"feature": feature, "name": name, **_metrics(R[np.arange(len(X)), chosen])})
    return sorted(
        probes,
        key=lambda p: (p["mean_regret"], p["worst_environment_regret"], p["feature"]),
    )


def _witness_ids(mask, severity):
    rows = np.flatnonzero(mask)
    return rows[np.argsort(-severity[rows], kind="stable")][:MAX_WITNESSES].tolist()


def _conflicts(X, R):
    """Find identical observed inputs whose unique optimal actions differ."""
    seen = {}
    conflicts = []
    for row, (features, regret) in enumerate(zip(X, R)):
        if regret[0] == regret[1]:
            continue
        key = tuple(features)
        action = int(regret[1] < regret[0])
        group = seen.setdefault(key, {})
        if action not in group and 1 - action in group:
            conflicts.append([group[1 - action], row])
        group.setdefault(action, row)
    return conflicts


def diagnose(X, R, pred, cut):
    """Return a JSON-ready diagnosis without reading data or running a predictor.

    X has eight Frontier features per row. R has two nonnegative log regrets
    per row with a zero for the optimal action. The four inputs use the same
    row order, with three consecutive rows per environment.
    """
    X = np.asarray(X, dtype=float)
    R = np.asarray(R, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(FEATURES) or not len(X) or len(X) % ROWS_PER_ENVIRONMENT:
        raise ValueError("X must have eight columns and a positive number of complete three-row environments")
    n = len(X)
    if R.shape != (n, 2) or not np.isfinite(R).all() or np.any(R < 0) or np.any(R.min(axis=1) != 0):
        raise ValueError("R must have two finite nonnegative regrets per row with a zero minimum")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite features")
    pred = _actions(pred, n, "pred")
    cut = _actions(cut, n, "cut")
    rows = np.arange(n)
    environment_id = rows // ROWS_PER_ENVIRONMENT
    p, c = R[rows, pred], R[rows, cut]
    delta = p - c
    en_delta = delta.reshape(-1, ROWS_PER_ENVIRONMENT).mean(axis=1)
    p_metrics, c_metrics = _metrics(p), _metrics(c)
    changed = pred != cut
    harms = delta > 0
    gains = delta < 0
    misses = p > 0
    conflicts = _conflicts(X, R)
    probes = _feature_probes(X, R, environment_id)

    evidence = {
        "paired_regressions": _witness_ids(harms, delta),
        "paired_improvements": _witness_ids(gains, -delta),
        "candidate_mistakes": _witness_ids(misses, p),
        "shared_mistakes": _witness_ids(misses & (c > 0), p),
    }
    evidence["worst_environment_regression"] = []
    if np.any(en_delta > 0):
        worst = int(np.argmax(en_delta))
        evidence["worst_environment_regression"] = list(
            range(worst * ROWS_PER_ENVIRONMENT, (worst + 1) * ROWS_PER_ENVIRONMENT)
        )

    def witness(row):
        return {
            "row": row,
            "environment": row // ROWS_PER_ENVIRONMENT,
            "row_in_environment": row % ROWS_PER_ENVIRONMENT,
            "features": X[row].tolist(),
            "regrets_by_action": R[row].tolist(),
            "optimal_actions": np.flatnonzero(R[row] == 0).tolist(),
            "pred_action": int(pred[row]),
            "cut_action": int(cut[row]),
            "pred_regret": float(p[row]),
            "cut_regret": float(c[row]),
            "regret_delta": float(delta[row]),
        }

    failures = []

    def record(code, count, witness_rows=()):
        failures.append({"code": code, "count": int(count), "rows": list(witness_rows)})

    if not np.any(changed):
        record("identical_actions", n, evidence["shared_mistakes"])
    if en_delta.mean() >= 0:
        record("no_mean_gain", 1, evidence["paired_regressions"])
    if np.any(harms):
        record("paired_row_regression", harms.sum(), evidence["paired_regressions"])
    if np.any(en_delta > 0):
        record("paired_environment_regression", (en_delta > 0).sum(), evidence["worst_environment_regression"])
    if p_metrics["worst_row_regret"] > c_metrics["worst_row_regret"]:
        record("worse_worst_row", 1, [int(np.argmax(p))])
    if p_metrics["worst_environment_regret"] > c_metrics["worst_environment_regret"]:
        worst = int(np.argmax(p.reshape(-1, ROWS_PER_ENVIRONMENT).mean(axis=1)))
        record("worse_worst_environment", 1, range(worst * ROWS_PER_ENVIRONMENT, (worst + 1) * ROWS_PER_ENVIRONMENT))
    if np.any(misses):
        record("remaining_regret", misses.sum(), evidence["candidate_mistakes"])
    if conflicts:
        record("identical_features_conflict", len(conflicts), [row for pair in conflicts[:MAX_WITNESSES] for row in pair])

    if conflicts:
        kind = "test_fallback_for_feature_conflicts"
        focus = [row for pair in conflicts[:MAX_WITNESSES] for row in pair]
        hypothesis = "Identical inputs require incompatible actions. Compare a fixed fallback in these groups."
    elif np.any(harms):
        kind = "test_guarded_override"
        focus = evidence["paired_regressions"] + evidence["paired_improvements"]
        hypothesis = "Restrict overrides of cut to a pre-decision feature rule that preserves the gains without the tail losses."
    elif np.any(misses):
        kind = "test_alternative_on_remaining_regret"
        focus = evidence["shared_mistakes"] + evidence["candidate_mistakes"]
        hypothesis = "Compare a raw-feature threshold with a pre-decision feature interaction on the remaining regret."
    elif c_metrics["mistakes"]:
        kind = "verify_grouped_transfer"
        focus = evidence["paired_improvements"]
        hypothesis = "Refit candidate and cut by whole environment before attributing the in-sample gains to the method."
    else:
        kind = "record_training_floor"
        focus = []
        hypothesis = "Both rules have zero observed regret. Keep the control and record that this prefix cannot show additional gain."

    return {
        "schema_version": 1,
        "scope": {"split": "training", "environments": n // ROWS_PER_ENVIRONMENT, "rows": n},
        "metrics": {
            "pred": p_metrics,
            "cut": c_metrics,
            "paired": {
                "mean_regret_delta": float(en_delta.mean()),
                "changed_rows": int(changed.sum()),
                "improved_rows": int(gains.sum()),
                "worsened_rows": int(harms.sum()),
                "tied_rows": int((delta == 0).sum()),
                "improved_environments": int((en_delta < 0).sum()),
                "worsened_environments": int((en_delta > 0).sum()),
                "worst_environment_delta": float(en_delta.max()),
            },
        },
        "failures": failures,
        "counterexamples": {key: [witness(row) for row in ids] for key, ids in evidence.items()},
        "feature_conflicts": [[witness(r) for r in pair] for pair in conflicts[:MAX_WITNESSES]],
        "feature_probes": {"split": "leave_one_environment_out", "raw_feature_stumps": probes},
        "next_request": {
            "kind": kind,
            "hypothesis": hypothesis,
            "rows": list(dict.fromkeys(focus)),
            "environments": sorted({row // ROWS_PER_ENVIRONMENT for row in focus}),
            "feature_hints": [p["feature"] for p in probes[:2]] if focus else [],
            "data_scope": "same_training_inputs_only",
            "evaluation": None if kind == "record_training_floor" else {
                "grouping": "whole_environment",
                "comparison": "paired_against_cut",
                "report": ["mean_regret", "worst_environment_regret", "worst_row_regret", "worsened_rows"],
            },
        },
    }
