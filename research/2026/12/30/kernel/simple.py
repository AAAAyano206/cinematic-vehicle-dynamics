"""Stateless cost-sensitive control for the three-row environments."""

import numpy as np


ROWS_PER_ENVIRONMENT = 3
FEATURE_COUNT = 8

# Fixed before fitting. Earlier families win exact validation ties.
FAMILIES = (
    ("constant", 0.0, 0.0),
    ("stump", 0.0, 0.0),
    *(("linear", penalty, 0.0) for penalty in (0.1, 1.0, 10.0)),
    *(("rbf", penalty, width) for penalty in (0.1, 1.0) for width in (0.5, 1.0, 2.0)),
)


def _features(X):
    values = np.asarray(X, dtype=float)
    if values.ndim != 2 or values.shape[1] != FEATURE_COUNT or not np.isfinite(values).all():
        raise ValueError("X must be a finite (N, 8) matrix")
    return values


def _constant(R):
    return {"kind": "constant", "action": int(R.mean(axis=0).argmin())}


def _stump(X, R):
    constant = _constant(R)
    best = float(R[:, constant["action"]].sum())
    result = constant
    for feature in range(X.shape[1]):
        order = np.argsort(X[:, feature], kind="stable")
        sorted_x = X[order, feature]
        boundaries = np.flatnonzero(sorted_x[:-1] < sorted_x[1:])
        if not len(boundaries):
            continue
        sums = np.cumsum(R[order], axis=0)
        left = sums[boundaries]
        costs = left + (sums[-1] - left)[:, ::-1]
        index, action = np.unravel_index(costs.argmin(), costs.shape)
        if costs[index, action] < best:
            best = costs[index, action]
            lo, hi = sorted_x[boundaries[index]:boundaries[index] + 2]
            split = min(lo / 2 + hi / 2, np.nextafter(hi, lo))
            result = {"kind": "stump", "feature": feature, "split": float(split), "left": int(action)}
    return result


def _distance2(a, b):
    return np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)


def _train(X, R, family):
    kind, penalty, width = family
    contrast = R[:, 0] - R[:, 1]
    if kind == "constant" or np.all(contrast <= 0) or np.all(contrast >= 0):
        return _constant(R)
    if kind == "stump":
        return _stump(X, R)

    center = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    Z = (X - center) / scale
    offset = float(contrast.mean())
    target = contrast - offset
    result = {"kind": kind, "center": center.tolist(), "scale": scale.tolist(), "offset": offset}
    if kind == "linear":
        weights = np.linalg.solve(Z.T @ Z + penalty * np.eye(Z.shape[1]), Z.T @ target)
    else:
        distance = _distance2(Z, Z)
        nonzero = distance[distance > 0]
        median = float(np.median(nonzero)) if len(nonzero) else 1.0
        bandwidth2 = max(width ** 2 * median, 1e-12)
        kernel = np.exp(-0.5 * distance / bandwidth2)
        weights = np.linalg.solve(kernel + penalty * np.eye(len(Z)), target)
        result.update(anchors=Z.tolist(), bandwidth2=bandwidth2)
    result["weights"] = weights.tolist()
    return result


def _fit_family(X, R, family, conditioned):
    fallback = _train(X, R, family)
    if not conditioned:
        return fallback
    contexts = []
    for cost in np.unique(X[:, 0]):
        rows = X[:, 0] == cost
        contexts.append({"cost": float(cost), "rule": _train(X[rows], R[rows], family)})
    return {"kind": "context", "fallback": fallback, "contexts": contexts}


def _predict(model, X):
    kind = model["kind"]
    if kind == "constant":
        return np.full(len(X), model["action"], dtype=int)
    if kind == "stump":
        return np.where(X[:, model["feature"]] <= model["split"], model["left"], 1 - model["left"])
    if kind == "context":
        result = _predict(model["fallback"], X)
        for context in model["contexts"]:
            rows = X[:, 0] == context["cost"]
            result[rows] = _predict(context["rule"], X[rows])
        return result
    Z = (X - model["center"]) / model["scale"]
    if kind == "linear":
        basis = Z
    elif kind == "rbf":
        basis = np.exp(-0.5 * _distance2(Z, np.asarray(model["anchors"])) / model["bandwidth2"])
    else:
        raise ValueError(f"unknown model kind: {kind}")
    return (basis @ model["weights"] + model["offset"] > 0).astype(int)


def fit(X, R, prior=None):
    """Fit from the supplied contiguous, three-row environments only."""
    X = _features(X)
    R = np.asarray(R, dtype=float)
    if R.shape != (len(X), 2) or not np.isfinite(R).all():
        raise ValueError("R must be a finite (N, 2) matrix of decision regrets")
    if not len(X) or len(X) % ROWS_PER_ENVIRONMENT:
        raise ValueError("training requires complete three-row environments")
    if len(X) == ROWS_PER_ENVIRONMENT:
        return _constant(R)

    groups = np.arange(len(X)) // ROWS_PER_ENVIRONMENT
    folds = [groups == group for group in np.unique(groups)]
    best = (float("inf"), float("inf"))
    for family in FAMILIES:
        for conditioned in (False, True):
            regret = []
            for held in folds:
                model = _fit_family(X[~held], R[~held], family, conditioned)
                picked = _predict(model, X[held])
                regret.append(float(R[held][np.arange(ROWS_PER_ENVIRONMENT), picked].mean()))
            score = (float(np.mean(regret)), max(regret))
            if score < best:
                best = score
                winner = family, conditioned
    family, conditioned = winner
    model = _fit_family(X, R, family, conditioned)
    model["selection"] = {"family": family[0], "penalty": family[1], "width": family[2],
                          "conditioned": conditioned, "mean_regret": best[0], "worst_regret": best[1]}
    return model


def predict(model, X):
    """Return one 0/1 decision per row, in input order."""
    return _predict(model, _features(X))
