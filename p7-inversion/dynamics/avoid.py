#!/usr/bin/env python3
"""P7.37 recipient clearance with B's actively steered and braked response."""

from dataclasses import asdict, dataclass, replace
import json
import runpy
import sys

import numpy as np

from check import curb_clearance
from solve import (CG, CURB, HANDOFF, OUT, P6, RATE, SHIFT, Case, curb_vertices,
                   export, integrate, replay, rotation, summarize)

sys.dont_write_bytecode = True
P4 = runpy.run_path(str(P6 / "side" / "solve.py"))["p4"]
P3 = P4.p3


@dataclass(frozen=True)
class Controls:
    steer_deg: float = 7.
    brake: float = .12
    switch_s: float = 1.069166667
    ramp_s: float = .04
    hold_s: float = .60
    recovery_s: float = .40
    recovery_deg: float = -1.5


def track(suffix):
    return np.loadtxt(OUT / f"36{suffix}.csv", delimiter=",", skiprows=1)


def state_from_row(track_rows, index):
    """Recover hidden P6 states from pose derivatives and exported wheel loads."""
    row = track_rows[index]
    derivative = (track_rows[index + 1] - track_rows[index - 1]) * RATE / 2
    loads = row[15:19]
    downforce = .43 * (row[4:6] @ row[4:6])
    deviations = loads - P3.STATIC_LOAD - P3.AERO_SHARE * downforce
    transfer_x = -sum(deviations[:2])
    transfer_y = (deviations[1] - deviations[0]) / .98
    state = np.zeros(23)
    state[:6] = row[1:7]
    state[6:10] = derivative[8:12]
    state[10:14] = row[8:12]
    state[14:20] = np.column_stack((row[12:15], derivative[12:15])).ravel()
    state[20] = transfer_x * P3.WHEELBASE / (P3.MASS * P3.CG_HEIGHT)
    state[21] = transfer_y * P3.TRACK / (P3.MASS * P3.CG_HEIGHT)
    state[22] = row[7]
    return state


def avoid(baseline, controls, end_s=4.):
    dt = 1 / RATE
    start = round(controls.switch_s * RATE)
    stop = round(end_s * RATE)
    rows = baseline[:stop + 1].copy()
    state = state_from_row(baseline, start)
    switch = rows[start, 0]
    end_ramp = switch + controls.ramp_s
    release = end_ramp + controls.hold_s
    commands = P3.command_curve(
        P3.Maneuver("", state[3], (
            (switch, np.rad2deg(state[22]), .135, 0., 0.),
            (end_ramp, controls.steer_deg, 0., controls.brake, 0.),
            (release, controls.steer_deg, 0., controls.brake, 0.),
            (release + controls.recovery_s, controls.recovery_deg, 0., controls.brake * .45, 0.),
            (release + controls.recovery_s + .35, controls.recovery_deg, 0., 0., 0.),
            (4., 0., .07, 0., 0.),
        )),
        np.arange(2 * len(rows) - 1) * (dt / 2),
    )
    for index in range(start + 1, len(rows)):
        state = P4.integrate(state, commands, None, 2 * (index - 1), dt)
        steer, _, _, _, loads, _ = P3.derivative(state, commands[2 * index], 0., 0., details=True)
        rows[index, 1:] = (*state[:6], steer, *state[10:14], *state[14:19:2], *loads)
    return rows


# Proxy components are expressed as [min,max] about the artist's unrotated ground origin.
COMPONENTS = np.array([
    [[-2.24, 2.53], [-.70, .70], [.24, .68]],   # bumpers, front apron and rear apron
    [[-1.78, 1.97], [-.94, .94], [.34, .92]],   # fenders, doors and engine body
    [[-1.30, .80], [-.73, .73], [.85, 1.42]],   # cabin and roof
    [[1.24, 1.90], [.72, .98], [0., .66]],    # front left tire
    [[1.24, 1.90], [-.98, -.72], [0., .66]],  # front right tire
    [[-1.56, -.90], [.72, .98], [0., .66]],   # rear left tire
    [[-1.56, -.90], [-.98, -.72], [0., .66]], # rear right tire
])


def frames(rows):
    return np.array([rotation(yaw, pitch, roll) for yaw, pitch, roll in rows[:, [3, 12, 13]]])


def projection_clearance(a, b):
    """Separate all pairs of projected component boxes using 2D SAT axes."""
    a_basis, b_basis = frames(a), frames(b)
    candidates = np.concatenate((a_basis[:, :2].transpose(0, 2, 1),
                                 b_basis[:, :2].transpose(0, 2, 1)), axis=1)
    candidates = candidates[:, :, [1, 0]] * [-1., 1.]
    lengths = np.linalg.norm(candidates, axis=2)
    directions = candidates / np.maximum(lengths[:, :, None], 1e-6)
    centers = COMPONENTS.mean(axis=2) - [0., 0., CG]
    radii = np.diff(COMPONENTS, axis=2)[:, :, 0] / 2
    a_axes = directions @ a_basis[:, :2]
    b_axes = directions @ b_basis[:, :2]
    delta = np.sum(directions * (a[:, None, 1:3] - b[:, None, 1:3]), axis=2)
    delta = delta[:, :, None, None] + (a_axes @ centers.T)[:, :, :, None] - (b_axes @ centers.T)[:, :, None, :]
    span = (abs(a_axes) @ radii.T)[:, :, :, None] + (abs(b_axes) @ radii.T)[:, :, None, :]
    margin = abs(delta) - span
    margin[lengths < 1e-6] = -np.inf
    separating = margin.max(axis=1)
    return separating.min(axis=(1, 2))


def main():
    source, hashes, _ = replay()
    controls = Controls()
    baseline = source["b"]
    b = avoid(baseline, controls)
    # Vehicle 36's oblique curb is moved in A's frame at the later approach.
    delay = .40
    approach = 1.143333333
    before = source["a"][round(approach * RATE)]
    after = source["a"][round((approach + delay) * RATE)]
    turn = after[3] - before[3]
    offset = rotation(turn, 0., 0.) @ [CURB.x - before[1], CURB.y - before[2], 0.]
    x, y = after[1:3] + offset[:2]
    curb = replace(CURB, x=x, y=y, angle=CURB.angle + turn)
    a, structure, forces = integrate(source, Case(curb, roof_mu=.20), handoff=HANDOFF + delay)
    result = summarize(a, structure, forces)

    handoff_b = round(controls.switch_s * RATE)
    last_side_load = np.flatnonzero(structure[:, 6] > 0.)[-1]
    first_curb = np.flatnonzero(structure[:, 11] > 0.)[0]
    assert handoff_b > last_side_load
    np.testing.assert_array_equal(b[:handoff_b + 1], baseline[:handoff_b + 1])
    gap = projection_clearance(a, b)
    clear_index = np.flatnonzero(gap <= 0.)[-1] + 1
    assert clear_index < first_curb
    assert gap[first_curb:].min() > .70

    # For the initial unloading tail, use P6's compressed door/front envelope.
    # The rectangular protocol used after separation intentionally overbounds that corner.
    tail = np.arange(handoff_b, clear_index)
    nominal = np.array([P4.signed_contact(a[i, 1:4], b[i, 1:4])[0] for i in tail])
    deformed = nominal + structure[tail, 1] + structure[tail, 2]
    assert deformed.min() > 0.
    b_to_curb, b_curb_time = curb_clearance(b, curb)
    assert b_to_curb > .3
    assert abs(result["final_roll_deg"] + 180.) < 10.
    assert result["maximum_absolute_euler_deg"]["yaw"] < 20.
    assert result["maximum_absolute_euler_deg"]["pitch"] < 12.
    assert (structure[-841:, 9] > 0.).all()
    assert (structure[-841:, 10] > 10.).all()
    assert (b[:, 15:19] > 0.).all()

    export(37, {**source, "b": b}, a, structure)
    (OUT / "37metrics.json").write_text(json.dumps({
        "source_sha256": hashes,
        "controls": asdict(controls),
        "p6_tail_minimum_clearance_after_deformation_m": deformed.min(),
        "compound_projected_clearance_since_s": a[clear_index, 0],
        "minimum_projected_clearance_from_curb_onset_m": gap[first_curb:].min(),
        "baseline_36_minimum_projected_clearance_from_its_curb_onset_m":
            projection_clearance(track("a"), track("b"))[round(1.14333333 * RATE):].min(),
        "b_curb_clearance_m": b_to_curb,
        "b_curb_clearance_s": b_curb_time,
        "handoff_a_s": HANDOFF - SHIFT + delay,
        "curb": asdict(curb),
        "curb_world_vertices_m": curb_vertices(curb).tolist(),
        "36_curb_to_37_reference_delay_s": delay,
        "roof_mu": .20,
        **result,
    }, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
