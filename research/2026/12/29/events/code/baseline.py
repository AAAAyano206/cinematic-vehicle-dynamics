"""Direct trajectory regression and synthetic fixtures for the contact-trace interface."""

import numpy as np


__all__ = ["fit", "trace"]

_FIELDS = ("q", "v", "f")
_CENTER = np.array([1.0, 1.0, 0.5])
_SCALE = np.array([0.32, 0.32, 0.5])
_RIDGE = 1e-4
_NUGGET = 1e-5
_LENGTHS = (0.90, 0.45, 1.80, 0.225, 3.60)
_FIXTURE_ACCELERATION = {"fixture-return": 64.0, "fixture-free": 0.0}


def _points(values, name):
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite (N, 3) array")
    return array


def _quadratic(points):
    a, b, e = points.T
    return np.column_stack((np.ones(len(points)), a, b, e, a*a, b*b, e*e, a*b, a*e, b*e))


def _labels(states, count):
    arrays = [np.asarray(states[key], dtype=float) for key in _FIELDS]
    for field, array in zip(_FIELDS, arrays):
        if array.ndim != 2 or array.shape[0] != count or not np.isfinite(array).all():
            raise ValueError(f"states[{field!r}] must have one finite trajectory per training input")
    q, v, f = arrays
    if q.shape != v.shape or q.shape[1] != f.shape[1] + 1 or f.shape[1] == 0:
        raise ValueError("Expected q and v with T+1 columns and f with T columns (T >= 1)")
    return np.concatenate(arrays, axis=1), (q.shape[1], q.shape[1] + v.shape[1])


def _fixed(points, labels, targets):
    features = _quadratic(points)
    gram = features.T @ features
    gram.flat[::len(gram) + 1] += _RIDGE
    gram[0, 0] -= _RIDGE
    coefficients = np.linalg.solve(gram, features.T @ labels)
    return _quadratic(targets) @ coefficients


def _distance(left, right):
    return np.linalg.norm(left[:, None] - right[None, :], axis=2)


def _covariance(distance, polynomial, length):
    r = np.sqrt(5.0) * distance / length
    return (1.0 + r + r*r/3.0) * np.exp(-r) + 0.15 * polynomial


def _factor(distance, polynomial, length):
    covariance = _covariance(distance, polynomial, length)
    covariance.flat[::len(covariance) + 1] += _NUGGET
    return np.linalg.cholesky(covariance)


def _loo_residuals(lower, centered):
    inverse_lower = np.linalg.solve(lower, np.eye(len(lower)))
    ones = inverse_lower.sum(axis=1)
    norm = ones @ ones
    precision_ones = inverse_lower.T @ ones
    precision_diag = np.sum(inverse_lower**2, axis=0) - precision_ones**2 / norm
    whitened = inverse_lower @ centered
    mean = ones @ whitened / norm
    alpha = inverse_lower.T @ (whitened - ones[:, None]*mean)
    return alpha / precision_diag[:, None]


def _selection_labels(centered, splits):
    channels = []
    for channel in np.split(centered, splits, axis=1):
        spread = channel.std(axis=0)
        informative = spread > 0
        if informative.any():
            scaled = channel[:, informative] / spread[informative]
            channels.append(scaled / informative.sum())
    return np.concatenate(channels, axis=1) if channels else centered[:, :0]


def _select_factor(distance, polynomial, selection):
    if len(distance) < 3 or selection.shape[1] == 0:
        return _LENGTHS[0], _factor(distance, polynomial, _LENGTHS[0])

    best = None
    for length in _LENGTHS:
        lower = _factor(distance, polynomial, length)
        error = float(np.abs(_loo_residuals(lower, selection)).sum(axis=1).mean())
        if best is None or error < best[0]:
            best = (error, length, lower)
    return best[1], best[2]


def _posterior(lower, covariance, labels):
    offset = labels.mean(axis=0)
    ones = np.linalg.solve(lower, np.ones(len(lower)))
    whitened = np.linalg.solve(lower, labels - offset)
    mean = (ones @ whitened) / (ones @ ones)
    projected = np.linalg.solve(lower, covariance)
    return offset + mean + projected.T @ (whitened - ones[:, None]*mean)


def _kernel(points, labels, targets, splits):
    features = _quadratic(points)[:, 1:]
    target_features = _quadratic(targets)[:, 1:]
    selection = _selection_labels(labels - labels[:1], splits)
    length, lower = _select_factor(_distance(points, points), features @ features.T, selection)
    cross = _covariance(_distance(points, targets), features @ target_features.T, length)
    return _posterior(lower, cross, labels)


def fit(x, states, query, kind):
    """Fit each q, v and f sample directly from the same training support."""
    points = (_points(x, "x") - _CENTER) / _SCALE
    targets = (_points(query, "query") - _CENTER) / _SCALE
    if not len(points):
        raise ValueError("fit requires at least one training trajectory")
    labels, splits = _labels(states, len(points))
    if kind == "fixed":
        prediction = _fixed(points, labels, targets)
    elif kind == "kernel":
        prediction = _kernel(points, labels, targets, splits)
    else:
        raise ValueError("kind must be 'fixed' or 'kernel'")
    q, v, f = np.split(prediction, splits, axis=1)
    return {"q": q, "v": v, "f": np.maximum(0.0, f)}


def trace(task, x, hz):
    """Evaluate a locally defined synthetic return or free-motion fixture in SI units."""
    if task not in _FIXTURE_ACCELERATION:
        raise ValueError("trace supports 'fixture-return' and 'fixture-free'")
    if hz not in (4800, 9600):
        raise ValueError("hz must be 4800 or 9600")
    inputs = _points(x, "x")
    if np.any(inputs[:, :2] <= 0) or np.any(inputs[:, 2] < 0):
        raise ValueError("stiffness and damping must be positive and excitation nonnegative")
    stiffness = 9000.0 * inputs[:, 0]
    damping = 36.0 * inputs[:, 1]
    external_acceleration = _FIXTURE_ACCELERATION[task]
    steps = int(hz) * 8 // 25
    dt = 1.0 / hz
    q = np.zeros((len(inputs), steps + 1))
    v = np.empty_like(q)
    f = np.empty((len(inputs), steps))
    v[:, 0] = 10.0 * inputs[:, 2]
    for step in range(steps):
        penetration = q[:, step]
        speed = v[:, step]
        reaction = np.where(penetration > 0, np.maximum(0., stiffness*penetration + damping*speed), 0.)
        f[:, step] = reaction
        v[:, step + 1] = speed + dt*(external_acceleration - reaction)  # Unit mass, 1 kg.
        q[:, step + 1] = penetration + dt*v[:, step + 1]
    return {"q": q, "v": v, "f": f}
