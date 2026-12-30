"""Identify the transport delay and feedback of a force-gated latent state."""

import numpy as np

from splitfit import FIELDS, HZ, UNITS, _digest, _exceeded, _refine_profile, _rollout, _scores, _validate


def _readout(delay, on, off, speed, loaded):
    slots = np.zeros((delay, len(speed)))
    values = np.empty_like(speed)
    for k in range(speed.shape[1]):
        state = slots[k % delay]
        values[:, k] = state
        state[:] = np.where(loaded[:, k], speed[:, k] + on * state, off * state)
    return values


def _identify(x, reference):
    q, v, force = reference["q"][:, :-1], reference["v"][:, :-1], reference["f"]
    loaded = force > 0
    if not loaded.any():
        return None
    a, b = x[:, :2].T
    features = np.stack((a[:, None] * q, a[:, None] * q ** 2, b[:, None] * v), axis=-1)
    first = loaded.argmax(axis=1)
    age = np.arange(q.shape[1]) - first[:, None]
    prefix = loaded & (age < max(3, int(np.log2(q.shape[1]) // 2)))
    design = features[prefix]
    norms = np.linalg.norm(design, axis=0)
    if len(design) < len(norms) or np.any(norms == 0):
        return None
    fit, _, rank, _ = np.linalg.lstsq(design / norms, force[prefix], rcond=None)
    if rank != len(norms):
        return None
    static = fit / norms
    rest = (force - features @ static) / b[:, None]
    noise = float(np.sqrt(np.mean(rest[prefix] ** 2)))
    threshold = max(16 * noise, 1e-9 * float(np.max(force)))
    signal = loaded & (abs(rest) > threshold)
    starts = (signal.argmax(axis=1) - first)[signal.any(axis=1)]
    starts = starts[starts > 0]
    if not len(starts):
        return None
    lags, votes = np.unique(starts, return_counts=True)
    winner = votes.argmax()
    delay = int(lags[winner])
    if 2 * votes[winner] < loaded.any(axis=1).sum() or delay >= q.shape[1]:
        return None
    echo = np.zeros_like(v)
    echo[:, delay:] = np.where(loaded[:, :-delay], v[:, :-delay], 0)
    initial = loaded & (age >= delay) & (age < 2 * delay)
    u = echo[initial]
    if u @ u <= 1e-16:
        return None
    gain = float(u @ rest[initial] / (u @ u))
    if abs(gain) <= 1e-12:
        return None
    state = rest / gain
    both = loaded[:, delay:] & loaded[:, :-delay]
    old = state[:, :-delay][both]
    if old @ old <= 1e-16:
        return None
    on = float(old @ (state[:, delay:] - v[:, :-delay])[both] / (old @ old))
    if abs(on) >= 1:
        return None
    evidence = {"delay": delay, "support": int(votes[winner]), "active_pairs": int(both.sum()),
                "on": on, "gain": gain}
    options = []
    for off in np.linspace(-0.95, 0.95, 39):
        memory = _readout(delay, on, float(off), v, loaded)
        raw = features @ static + b[:, None] * gain * memory
        prediction = np.where(q > 0, np.maximum(raw, 0), 0)
        options.append((float(np.sqrt(np.mean((prediction - force) ** 2))), float(off)))
    best = min(options)
    reset = min(options, key=lambda item: abs(item[1]))
    evidence.update(force_rmse=best[0], reset_rmse=reset[0])
    return [*static.tolist(), gain], evidence, [best[1], reset[1]]


def propose(parent, x, reference, budget=6):
    """Generate and audit no more than six true rollouts, including the parent."""
    x = np.asarray(x, dtype=float)
    reference = {key: np.asarray(reference[key], dtype=float) for key in FIELDS}
    _validate(parent, x, reference, budget)
    base = _rollout(parent, x)
    if _exceeded(base) or not all(np.isfinite(s).all() for s in base.values()):
        raise ValueError("a finite, non-exceeding parent is required")
    baseline = _scores(base, reference)
    start = float(np.mean(baseline / UNITS))
    winner, cost = parent, start
    trials = []
    fit = _identify(x, reference) if start else None
    evidence = None
    if fit is not None:
        force, evidence, decay = fit
        p = reference["q"][:, :-1:8].ravel()
        v = reference["v"][:, :-1:8].ravel()
        target = (np.diff(reference["v"]) * HZ - parent["beta"] * reference["f"])[:, ::8].ravel()
        terms, coeff, error = _refine_profile(p, v, target, np.ones(len(p)), np.array(parent["terms"]))
        evidence["acceleration_rmse"] = float(error)
        acceleration = dict(terms=terms.tolist(), weights=coeff.tolist())
        state = dict(d=evidence["delay"], on=evidence["on"], force=force)
        candidates = [("retimed", dict(parent, **state, off=off, **acceleration)) for off in decay]
        candidates += [
            ("retimed_force_only", dict(parent, **state, off=decay[0])),
            ("acceleration_only", dict(parent, **acceleration)),
            ("old_delay", dict(parent, force=force, **acceleration)),
        ]
        seen = {_digest(parent)}
        for method, candidate in candidates:
            tag = _digest(candidate)
            if tag in seen or len(trials) >= budget - 1:
                continue
            seen.add(tag)
            with np.errstate(over="ignore", invalid="ignore"):
                states = _rollout(candidate, x)
            row = dict(method=method, model=candidate, digest=tag, admitted=False)
            if not all(np.isfinite(s).all() for s in states.values()):
                trials.append(dict(row, status="nonfinite", bad=1, harmed=[]))
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                errors = _scores(states, reference)
            if not np.isfinite(errors).all():
                trials.append(dict(row, status="nonfinite_score", bad=1, harmed=[]))
                continue
            harmed = np.flatnonzero((errors > baseline).any(axis=1)).tolist()
            bad = _exceeded(states)
            measured = float(np.mean(errors / UNITS))
            admit = not harmed and not bad and measured < start
            if admit and measured < cost:
                winner, cost = candidate, measured
            trials.append(dict(row, status="evaluated", admitted=admit, cost=measured,
                               bad=bad, harmed=harmed))
    return dict(winner=winner, winner_cost=cost, winner_digest=_digest(winner),
                parent_cost=start, parent_digest=_digest(parent), evidence=evidence,
                trials=trials, rollouts=1 + len(trials))
