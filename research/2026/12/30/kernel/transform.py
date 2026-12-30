"""Generate PSI candidates along per-trajectory feasible tangent directions."""

import numpy as np

from propose import (
    FIELDS, UNITS, _digest, _exceeded, _feature, _propagate, _runner,
    _scores, _shapes, _validate,
)


def _project(direction, normals):
    """Project successively away from predicted ascent for each trajectory."""
    lengths = np.linalg.norm(normals, axis=1)
    normals = normals[lengths > 1e-14] / lengths[lengths > 1e-14, None]
    step = direction.copy()
    for _ in range(32):
        prev = step.copy()
        for normal in normals:
            step -= max(0.0, float(normal @ step)) * normal
        if np.linalg.norm(step - prev) <= 1e-10 * max(1.0, np.linalg.norm(step)):
            break
    return step


def _cap(blocks, residuals, step):
    """Exact admissible radius for the linearized q/v/F errors of each case."""
    limit = 1.0
    for block, residual in zip(blocks, residuals):
        change = block @ step
        linear = 2 * np.mean(residual * change, axis=1)
        quadratic = np.mean(change ** 2, axis=1)
        moving = quadratic > 0
        if np.any(moving):
            limit = min(limit, float(np.min(-linear[moving] / quadratic[moving])))
    return max(0.0, limit)


def _directions(parent, x, base, reference):
    q = base["q"][:, :-1]
    old = {tuple(term) for term in parent["terms"]}
    shapes = [()] + [
        shape for shape in _shapes(q)
        if len(shape) == 2 and all((c, w) not in old for c, w, _ in shape)
    ]
    existing = [np.ones_like(q), base["v"][:, :-1]]
    existing.extend(np.tanh((q - center) / width) for center, width in parent["terms"])
    forcing = [*existing, *(_feature(q, shape) for shape in shapes[1:])]
    jac = _propagate(parent, x, base, np.stack(forcing, axis=-1))
    residuals = [(base[key] - reference[key]) / unit for key, unit in zip(FIELDS, UNITS)]
    old_dim = len(existing)
    bounds = np.array([30.0, 1.0, *([40.0] * (old_dim - 2))])
    for index, shape in enumerate(shapes):
        keep = list(range(old_dim))
        if shape:
            keep.append(old_dim + index - 1)
        blocks = [jac[key][..., keep] / unit for key, unit in zip(FIELDS, UNITS)]
        if not all(np.isfinite(block).all() for block in blocks):
            continue
        rms = np.sqrt(sum(np.mean(block ** 2, axis=(0, 1)) for block in blocks))
        if not np.isfinite(rms).all():
            continue
        scale = 1 / np.maximum(rms, 1e-8)
        scaled = [block * scale for block in blocks]
        normals = np.concatenate([
            np.mean(error[..., None] * block, axis=1)
            for error, block in zip(residuals, scaled)
        ])
        gram = sum(
            block.reshape(-1, len(keep)).T @ block.reshape(-1, len(keep))
            / (block.shape[0] * block.shape[1]) for block in scaled
        )
        direction = np.linalg.solve(gram + 1e-4 * np.eye(len(keep)), -normals.sum(0) / len(x))
        for start in (direction, -normals.mean(0)):
            step = _project(start, normals) * scale
            cap = _cap(blocks, residuals, step)
            trust = np.r_[bounds, 40.0] if shape else bounds
            cap = min(cap, 1 / max(1.0, float(np.max(abs(step) / trust))))
            if cap > 1e-8 and np.linalg.norm(step) > 1e-10:
                yield shape, step * (0.8 * cap), blocks


def _model(parent, shape, step):
    n = len(parent["weights"])
    terms = [list(term) for term in parent["terms"]]
    weights = (np.asarray(parent["weights"]) + step[:n]).tolist()
    for center, width, sign in shape:
        terms.append([center, width])
        weights.append(float(sign * step[-1]))
    return dict(parent, terms=terms, weights=weights)


def propose(parent, x, reference, budget=6):
    """Return a JSON receipt with at most budget integrations, parent included."""
    x = np.asarray(x, dtype=float)
    reference = {key: np.asarray(reference[key], dtype=float) for key in FIELDS}
    _validate(parent, x, reference, budget)
    run = _runner()
    base = run(parent, x)[0]
    if not all(np.isfinite(base[key]).all() for key in FIELDS) or _exceeded(base):
        raise ValueError("development parent must have finite, non-exceeding trajectories")
    initial = _scores(base, reference)
    parent_cost = float(np.mean(initial / UNITS))
    winner, cost = parent, parent_cost
    digest = _digest(parent)
    seen = {digest}
    queue = []
    for shape, step, blocks in _directions(parent, x, base, reference):
        for fraction in (1.0, 0.5, 0.25):
            update = step * fraction
            proxy = {key: base[key] + unit * (block @ update)
                     for key, unit, block in zip(FIELDS, UNITS, blocks)}
            scores = _scores(proxy, reference)
            if not np.isfinite(scores).all() or np.any(scores > initial + 1e-12 * UNITS):
                continue
            candidate = _model(parent, shape, update)
            tag = _digest(candidate)
            if tag not in seen:
                seen.add(tag)
                queue.append((float(np.mean(scores / UNITS)), tag, candidate, fraction, shape))
    trials = []
    for predicted, tag, candidate, fraction, shape in sorted(queue)[:budget - 1]:
        record = dict(digest=tag, model=candidate, proxy_cost=predicted,
                      shape=[list(term) for term in shape], step_fraction=fraction,
                      admitted=False)
        try:
            states = run(candidate, x)[0]
            finite = all(np.isfinite(states[key]).all() for key in FIELDS)
        except (AssertionError, FloatingPointError, OverflowError):
            finite = False
        if not finite:
            trials.append(dict(record, status="nonfinite", bad=1, harmed=[]))
            continue
        errors = _scores(states, reference)
        harmed = np.flatnonzero((errors > initial).any(axis=1)).tolist()
        bad = _exceeded(states)
        measured = float(np.mean(errors / UNITS))
        switches = int(((states["f"] > 0) != (base["f"] > 0)).any(axis=1).sum())
        admit = not bad and not harmed and measured < parent_cost
        if admit and measured < cost:
            winner, cost = candidate, measured
        trials.append(dict(record, status="evaluated", bad=bad, exceeded=bad,
                           harmed=harmed, cost=measured, branch_changed=switches,
                           admitted=admit))
    return dict(parent_digest=digest, parent_cost=parent_cost, winner=winner,
                winner_digest=_digest(winner), winner_cost=cost, trials=trials,
                screened=len(queue), rollouts=1 + len(trials))
