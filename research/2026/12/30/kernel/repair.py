"""Grow PSI equations from caller-supplied physical development traces."""

import hashlib
import json

import numpy as np


HZ = 4800
STEPS = 1536
FIELDS = ("q", "v", "f")
UNITS = np.array([0.1, 1.0, 1000.0, 1.0, 10.0])


def _rollout(model, x):
    """The force-gated, 4800 Hz subset of the deployed Switching integrator."""
    q = np.zeros((len(x), STEPS + 1))
    v = np.zeros_like(q)
    v[:, 0] = 10 * x[:, 2]
    f = np.empty((len(x), STEPS))
    memory = np.zeros((model["d"], len(x)))
    a, b = x[:, :2].T
    c, e, h, g = model["force"]
    weights = model["weights"]
    for step in range(STEPS):
        p, s = q[:, step], v[:, step]
        slot = memory[step % len(memory)]
        force = np.where(p > 0, np.maximum(0, a * p * (c + e * p) + b * (h * s + g * slot)), 0.0)
        f[:, step] = force
        slot[:] = np.where(force > 0, s + model["on"] * slot, model["off"] * slot)
        acceleration = weights[0] + weights[1] * s + model["beta"] * force
        for (center, width), coefficient in zip(model["terms"], weights[2:]):
            acceleration += coefficient * np.tanh((p - center) / width)
        v[:, step + 1] = s + acceleration / HZ
        q[:, step + 1] = p + v[:, step + 1] / HZ
    return {"q": q, "v": v, "f": f}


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


def _proposals(parent, x, base, reference, parent_scores):
    q = base["q"][:, :-1]
    shapes = _shapes(q)
    old_terms = {tuple(term) for term in parent["terms"]}
    shapes = [shape for shape in shapes if all(
        (center, width) not in old_terms for center, width, _ in shape)]
    if not shapes:
        return [], 0
    old_forcing = _parent_forcing(parent, base)
    forces = [_feature(q, shape) for shape in shapes]
    combined = _propagate(parent, x, base, np.stack([*old_forcing, *forces], axis=-1))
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


def _profile(q, v, target, weights, terms):
    columns = np.column_stack((np.ones_like(q), v, np.tanh(
        (q[:, None] - terms[:, 0]) / terms[:, 1])))
    design = columns * weights[:, None]
    coeff = np.linalg.lstsq(design, target, rcond=1e-10)[0]
    residual = target - design @ coeff
    return design, coeff, residual


def _refine_profile(q, v, target, weights, terms):
    design, coeff, residual = _profile(q, v, target, weights, terms)
    for _ in range(12):
        offsets = (q[:, None] - terms[:, 0]) / terms[:, 1]
        amplitude = weights[:, None] * coeff[2:] * (1 - np.tanh(offsets) ** 2)
        jacobian = np.stack((-amplitude / terms[:, 1], -amplitude * offsets), axis=-1)
        jacobian = jacobian.reshape(len(q), -1)
        jacobian -= design @ np.linalg.lstsq(design, jacobian, rcond=1e-10)[0]
        scale = np.linalg.norm(jacobian, axis=0)
        scale = np.maximum(scale, 1e-12)
        change = np.linalg.lstsq(jacobian / scale, residual, rcond=1e-8)[0] / scale
        change = change.reshape(terms.shape)
        change /= max(1.0, float(np.max(abs(change[:, 0]) / terms[:, 1])),
                      float(np.max(abs(change[:, 1]))))
        cost = residual @ residual
        for fraction in (1.0, 0.5, 0.25, 0.125):
            moved = terms.copy()
            moved[:, 0] += fraction * change[:, 0]
            moved[:, 1] = terms[:, 1] * np.exp(fraction * change[:, 1])
            if np.any(moved[:, 1] < 1e-6) or np.any(moved[:, 1] > 10):
                continue
            fit = _profile(q, v, target, weights, moved)
            if fit[2] @ fit[2] < cost:
                terms, (design, coeff, residual) = moved, fit
                break
        else:
            break
    return terms, coeff, float(np.sqrt(np.mean(residual ** 2)))


def _fit_contact(parent, x, reference):
    """Fit four existing force coefficients on observed positive-contact steps."""
    q, v, f = reference["q"][:, :-1], reference["v"][:, :-1], reference["f"]
    memory = np.zeros((parent["d"], len(x)))
    delayed = np.empty_like(f)
    for step in range(STEPS):
        slot = memory[step % len(memory)]
        delayed[:, step] = slot
        slot[:] = np.where(f[:, step] > 0, v[:, step] + parent["on"] * slot, parent["off"] * slot)
    a, b = x[:, :2].T
    loaded = (q > 0) & (f > 0)
    if not np.any(loaded):
        return parent["force"]
    columns = [a[:, None] * q, a[:, None] * q ** 2, b[:, None] * v, b[:, None] * delayed]
    design = np.column_stack([column[loaded] for column in columns])
    scale = np.linalg.norm(design, axis=0)
    scale = np.maximum(scale, 1e-12)
    old = np.asarray(parent["force"])
    correction = np.linalg.lstsq(design / scale, f[loaded] - design @ old, rcond=1e-8)[0]
    return (old + correction / scale).tolist()


def _split_profile(terms, coeff, fraction):
    """Replace the strongest term by two shifted terms with a tied amplitude."""
    index = int(np.argmax(abs(coeff[2:])))
    center, width = terms[index]
    shift = width * fraction
    if abs(coeff[index + 2]) <= 1e-12 or center - shift == center + shift:
        return None
    geometry = terms.tolist()
    weights = coeff.tolist()
    geometry[index:index + 1] = [[center - shift, width], [center + shift, width]]
    half = weights[index + 2] / 2
    weights[index + 2:index + 3] = [half, half]
    return geometry, weights


def _reference_proposals(parent, x, reference):
    """Fit acceleration on supplied states, then leave admission to closed loop."""
    stride = 8
    q = reference["q"][:, :-1:stride]
    v = reference["v"][:, :-1:stride]
    target = (np.diff(reference["v"], axis=1) * HZ - parent["beta"] * reference["f"])[:, ::stride]
    old_terms = np.asarray(parent["terms"])
    observed = parent["weights"][0] + parent["weights"][1] * v
    for (center, width), coeff in zip(old_terms, parent["weights"][2:]):
        observed += coeff * np.tanh((q - center) / width)
    env_rms = np.sqrt(np.mean((target - observed) ** 2, axis=1))
    floor = max(1e-6, float(np.quantile(env_rms, 0.25)))
    env_weight = floor / np.maximum(env_rms, floor)
    q, v, target = q.ravel(), v.ravel(), target.ravel()
    weights = np.repeat(env_weight, (STEPS + stride - 1) // stride)
    target *= weights
    incumbent, coeff, _ = _refine_profile(q, v, target, weights, old_terms)
    corrected = _fit_contact(parent, x, reference)
    split = []
    for fraction, contact in ((0.025, corrected), (0.025, parent["force"]),
                              (0.10, corrected), (0.005, corrected)):
        equation = _split_profile(incumbent, coeff, fraction)
        if equation is not None:
            terms, coeffs = equation
            candidate = dict(parent, terms=terms, weights=coeffs, force=contact)
            split.append((candidate, {"method": "reference_acceleration", "structure": "split",
                                      "width_fraction": fraction,
                                      "contact_refit": contact != parent["force"]}))
    seeds = []
    for shape in _shapes(q):
        fresh = [(c, w) for c, w, _ in shape]
        terms = np.vstack((incumbent, fresh))
        if len(np.unique(terms, axis=0)) != len(terms):
            continue
        _, _, residual = _profile(q, v, target, weights, terms)
        seeds.append((float(residual @ residual), terms, shape))
    seeds.sort(key=lambda item: item[0])
    proposals = {}
    for _, terms, shape in seeds[:6]:
        terms, coeff, cost = _refine_profile(q, v, target, weights, terms)
        if np.max(abs(coeff[len(parent["weights"]):])) <= 1e-12:
            continue
        model = dict(parent, terms=terms.tolist(), weights=coeff.tolist())
        proposals[_digest(model)] = (cost, model, shape)
    return split, sorted(proposals.values(), key=lambda item: item[0]), len(seeds) + len(split)


def _propose_physics(parent, x, reference, budget=6):
    """Return JSON candidates and the guarded winner, including a parent fallback."""
    x = np.asarray(x, dtype=float)
    reference = {key: np.asarray(reference[key], dtype=float) for key in FIELDS}
    _validate(parent, x, reference, budget)
    base = _rollout(parent, x)
    if not all(np.isfinite(base[key]).all() for key in FIELDS) or _exceeded(base):
        raise ValueError("development parent must have finite, non-exceeding trajectories")

    parent_scores = _scores(base, reference)
    parent_cost = float(np.mean(parent_scores / UNITS))
    candidates = []
    screened = 0
    if parent_cost > 0:
        split, fitted, seeds = _reference_proposals(parent, x, reference)
        tangent, axes = _proposals(parent, x, base, reference, parent_scores)
        screened = seeds + axes
        profiles = [(model, {"method": "reference_acceleration", "seed_shape": shape,
                             "proxy_acceleration_rmse": cost}) for cost, model, shape in fitted]
        jets = [(model, {"method": "branch_tangent", "shape": shape, "step_fraction": fraction,
                         "proxy_harmed": rank[0], "proxy_cost": rank[1]})
                for rank, model, shape, fraction in tangent]
        head = max(1, budget - 2)
        references = split[:2] + profiles + split[2:]
        candidates = references[:head] + jets[:1] + references[head:] + jets[1:]
    winner, winner_cost = parent, parent_cost
    trials = []
    seen = {_digest(parent)}
    for model, detail in candidates:
        digest = _digest(model)
        if digest in seen:
            continue
        if len(trials) == budget - 1:
            break
        seen.add(digest)
        trial = dict(detail, digest=digest, model=model)
        try:
            result = _rollout(model, x)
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



def propose(parent, x, reference, *, budget=6):
    """Run the physical candidate generator with the grow.py operator interface."""
    return _propose_physics(parent, x, reference, budget)
