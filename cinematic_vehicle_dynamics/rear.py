"""Near/far load paths and irreversible clip releases in the rear-end case."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import pads as p5
from .chassis import HEADER

motion = p5.motion
EXPORT_HZ = p5.EXPORT_HZ
STRUCTURE_HEADER = "t,near,far,beam,clip,force,work"
# For branch elements, normal force = axial force * cosine; virtual work
# requires the normal-equivalent displacement to be axial shortening / cosine.
COSINE = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.70, 1.0, 1.0])
STIFFNESS = 1e6 * np.array([18.0, 15.0, 19.0, 15.0, 12.0, 17.0, 0.55, 7.0, 10.0]) * COSINE**2
YIELD = 1e3 * np.array([45.0, 54.0, 75.0, 33.0, 38.0, 59.0, 9.0, 9.0, 10.4]) * COSINE
HARDENING = 1e6 * np.array([2.3, 1.15, 2.15, 1.8, 0.90, 1.95, 0.30, 0.85, 1.2]) * COSINE**2
CLIP_OPENING_RATIO = 0.24
CLIP_LIMITS_M = np.array([0.008, 0.012, 0.018, 0.024])
CASES = ("18", "coupled"), ("19", "fixed")
SUFFIXES = ("a", "b", "pulse", "structure")


class Series:
    """Exact axial return mapping in normal-equivalent coordinates."""

    def __init__(self, start, end, plastic):
        self.parts = slice(start, end)
        self.compliance = 1.0 / STIFFNESS[self.parts]
        self.hardening = HARDENING[self.parts]
        self.yield_force = YIELD[self.parts]
        self.old = plastic[self.parts]
        thresholds = self.yield_force + self.hardening * self.old
        ordered = np.argsort(thresholds)
        self.force_knots = np.r_[0.0, thresholds[ordered]]
        slope = np.r_[
            self.compliance.sum(), self.compliance.sum() + np.cumsum(1.0 / self.hardening[ordered])
        ]
        self.stroke_knots = np.r_[
            self.old.sum(), self.old.sum() + np.cumsum(slope[:-1] * np.diff(self.force_knots))
        ]
        self.slopes = slope
        self.zero = self.stroke_knots[0]

    def force(self, stroke):
        if stroke <= self.zero:
            return 0.0
        index = np.searchsorted(self.stroke_knots, stroke, side="right") - 1
        return self.force_knots[index] + (stroke - self.stroke_knots[index]) / self.slopes[index]

    def stroke(self, force):
        index = np.searchsorted(self.force_knots, force, side="right") - 1
        return self.stroke_knots[index] + (force - self.force_knots[index]) * self.slopes[index]

    def state(self, force):
        plastic = np.maximum(self.old, (force - self.yield_force) / self.hardening)
        return plastic, plastic + self.compliance * force


def load_paths(closure, old):
    """A rear in series with two copper paths sharing one front node."""
    zero = old[:3].sum() + min(old[3:6].sum(), old[6:].sum())
    if closure <= zero:
        return np.zeros(3), old, old
    rear, near, far = (Series(part, part + 3, old) for part in (0, 3, 6))
    # At each copper knot F = F_near + F_far. A rear adds its series
    # displacement. Also insert any rear yield inside a copper segment.
    node_knots = np.unique(np.r_[near.stroke_knots, far.stroke_knots])
    front_forces = np.array([near.force(x) + far.force(x) for x in node_knots])
    final_slope = 1.0 / near.slopes[-1] + 1.0 / far.slopes[-1]
    rear_nodes = np.interp(rear.force_knots, front_forces, node_knots)
    beyond = rear.force_knots > front_forces[-1]
    rear_nodes[beyond] = (
        node_knots[-1] + (rear.force_knots[beyond] - front_forces[-1]) / final_slope
    )
    knots = np.unique(np.r_[node_knots, rear_nodes])
    closures = np.array([x + rear.stroke(near.force(x) + far.force(x)) for x in knots])
    if closure <= closures[-1]:
        node = np.interp(closure, closures, knots)
    else:
        combined_slope = 1.0 + rear.slopes[-1] * final_slope
        node = knots[-1] + (closure - closures[-1]) / combined_slope
    near_force = near.force(node)
    far_force = far.force(node)
    forces = np.array([near_force + far_force, near_force, far_force])
    states = [branch.state(force) for branch, force in zip((rear, near, far), forces)]
    plastic, total = (np.concatenate(parts) for parts in zip(*states))
    return forces, plastic, total


def solve(hz, mode, drivers, pads):
    dt = 1.0 / hz
    times = np.arange(p5.DURATION * hz + 1) * dt
    step_times = np.arange(2 * len(times) - 1) * dt / 2
    commands = [motion.prepare_commands(driver, step_times) for driver in drivers]
    states = [motion.initialize(driver) for driver in drivers]
    data = np.empty((2, len(times), 19))
    pulse = np.empty((len(times), len(p5.PULSE_COLUMNS)))
    structure = np.empty((len(times), len(STRUCTURE_HEADER.split(","))))
    diagnostics = np.zeros((len(times), 4))
    plastic = np.zeros(len(STIFFNESS))
    was_clear = was_engaged = False
    clips = 0
    impulse_error = 0.0
    for i, t in enumerate(times):
        for car, state in enumerate(states):
            steer, *_, loads, _ = motion.p3.derivative(
                state, commands[car][0][2 * i], 0.0, 0.0, details=True
            )
            data[car, i] = [
                t,
                *state[:6],
                steer,
                *state[10:14],
                state[14],
                state[16],
                state[18],
                *loads,
            ]
        a, b = [state[:2] + motion.rotate(state[2], pad) for state, pad in zip(states, pads)]
        closure, slip = b - a
        eligible = abs(slip) <= p5.PAD_WINDOW_M and (was_clear or was_engaged)
        forces, total = np.zeros(3), plastic
        if eligible and mode != "off":
            forces, plastic, total = load_paths(closure, plastic)
        structure_force, near_force, far_force = forces
        a_permanent = plastic[:3].sum()
        b_permanent = plastic[3:6].sum()
        reference = a_permanent + min(b_permanent, plastic[6:].sum())
        # The fixed control keeps the live local damage offset and the model's
        # eligibility gate. Only the feedback law at the hit face changes.
        force = structure_force
        if mode == "fixed" and eligible:
            force = p5.FROZEN_STIFFNESS * max(0.0, closure - a_permanent - b_permanent)
        was_clear = closure <= reference
        was_engaged = structure_force > 0.0

        arms = [(a + b) / 2 - state[:2] for state in states]
        shear = 0.0
        if force > 0.0:
            va, vb = [
                motion.rotate(state[2], state[3:5]) + state[5] * motion.perp(arm)
                for state, arm in zip(states, arms)
            ]
            limit = p5.FRICTION * force
            shear = float(np.clip((vb[1] - va[1]) * p5.SHEAR_DAMPING, -limit, limit))
        near_stroke, far_stroke = total[4:6].sum(), total[7:9].sum()
        pull = CLIP_OPENING_RATIO * max(0.0, near_stroke - far_stroke)
        if structure_force > 0.0:
            clips = max(clips, np.count_nonzero(pull >= CLIP_LIMITS_M))
        plastic_work = YIELD @ plastic + 0.5 * (HARDENING @ plastic**2)
        elastic_energy = 0.5 * (STIFFNESS @ (total - plastic) ** 2)
        a_total, b_total = total[:3].sum(), total[3:6].sum()
        shortening = a_total + b_total
        pulse[i] = [
            t,
            closure,
            shortening,
            force,
            shear,
            slip,
            a_total,
            b_total,
            a_permanent,
            b_permanent,
            *plastic[:6],
            structure_force,
            plastic_work,
            shortening - closure,
            elastic_energy,
        ]
        structure[i] = [
            t,
            near_stroke,
            far_stroke,
            total[6] * COSINE[6],
            clips / len(CLIP_LIMITS_M),
            force,
            plastic_work,
        ]
        far_total = total[6:].sum()
        active_node = b_total if near_force > 0.0 else far_total
        common_node_error = b_total - far_total if near_force > 0.0 and far_force > 0.0 else 0.0
        diagnostics[i] = [near_force, far_force, a_total + active_node - closure, common_node_error]
        if i + 1 == len(times):
            break
        if force > 0.0:
            impulse = dt * np.array([force, shear])
            before = sum(motion.rotate(state[2], state[3:5]) for state in states)
            for car, state in enumerate(states):
                p5.impulse_step(state, arms[car], (1 - 2 * car) * impulse)
            after = sum(motion.rotate(state[2], state[3:5]) for state in states)
            impulse_error = max(impulse_error, motion.p3.MASS * np.linalg.norm(after - before))
        states = [
            motion.integrate(state, *command, 2 * i, dt) for state, command in zip(states, commands)
        ]
    return data, pulse, structure, diagnostics, impulse_error, plastic


def rear_impact(mode="coupled", severe=True):
    if mode not in ("coupled", "fixed", "off"):
        raise ValueError("unknown feedback mode")
    a, b = p5.DRIVERS
    delta, offset = (3.6, 0.56) if severe else (0.0, 1.0)
    drivers = (replace(a, y=offset * a.y), replace(b, speed=b.speed + delta, x=b.x - 1.658 * delta))
    return solve(EXPORT_HZ, mode, drivers, p5.PADS * np.array([1, offset]))


def export_rear(folder, mode="coupled", severe=True):
    tracks, pulse, structure, _, error, _ = rear_impact(mode, severe)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for key, values, header in [
        ("a", tracks[0], HEADER),
        ("b", tracks[1], HEADER),
        ("pulse", pulse, p5.PULSE_HEADER),
        ("structure", structure, STRUCTURE_HEADER),
    ]:
        np.savetxt(
            folder / (key + ".csv"), values, delimiter=",", header=header, fmt="%.9f", comments=""
        )
    active = pulse[:, 3] > 0
    metrics = dict(
        mode=mode,
        severe=severe,
        rate_hz=EXPORT_HZ,
        first_load_s=float(pulse[active, 0][0]) if active.any() else None,
        released_clips=int(round(structure[-1, 4] * len(CLIP_LIMITS_M))),
        impulse_ns=float(pulse[:, 3].sum() / EXPORT_HZ),
        rear_set_m=float(pulse[-1, 8]),
        front_set_m=float(pulse[-1, 9]),
        max_momentum_residual_ns=float(error),
    )
    (folder / "summary.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return metrics
