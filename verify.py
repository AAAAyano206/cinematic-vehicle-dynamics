"""Reproduce Rebar spark births and verify local damage and historical records."""
import argparse
import json
from pathlib import Path

import numpy as np

from contacts import PARTICLE_COLUMNS, load_history, sparks, trails
from deformation import _quaternion_matrix, deform_tick
from fixture import example_body
from surface import Support


DATA = Path(__file__).resolve().parent / "data"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_geometry(states, contacts):
    body = example_body()
    support = Support(body)
    old_samples = []
    first = deform_tick(body, states, 0, coupled=True)
    roof_ticks = (198, 211, 240, 249)
    for tick, state in enumerate(states):
        mesh = deform_tick(body, states, tick, coupled=True)
        old = mesh["old_damage"]
        require(old.sum() == 2, "fixture lost its two left-door vertices")
        local = mesh["position_local"]
        np.testing.assert_allclose(np.linalg.norm(mesh["normal"], axis=1), 1, atol=2e-6)
        if tick == 84:
            baseline = local[old].copy()
            require(np.all(baseline[:, 0] > first["position_local"][old, 0]),
                    "left door did not move inward")
            require(np.all(local[[2, 3], 0] > body.position[[2, 3], 0]),
                    "inner door did not follow the outer door")
        if tick >= 84:
            np.testing.assert_array_equal(local[old], baseline)
            old_samples.append(mesh["position"][old].copy())
        if tick in roof_ticks:
            supports = np.array([state[f"d{i}"] for i in range(4)])
            # Rear support centres sit just inside the taper at y = -0.90.
            # All four points have full height weighting; apply total travel once.
            rear_fraction = (-.90 + 1.28) / (-.88 + 1.28)
            rear_taper = rear_fraction ** 2 * (3 - 2 * rear_fraction)
            expected = np.maximum(supports, 0) * [rear_taper, rear_taper, 1, 1]
            np.testing.assert_allclose(body.position[4:8, 2] - local[4:8, 2],
                                       expected, rtol=0, atol=1e-7)
        support.resolve(mesh, _quaternion_matrix(state), mesh["car_position"], tick)
        if tick >= 84:
            np.testing.assert_array_equal(local[old], baseline)
    require(not np.array_equal(old_samples[0], old_samples[-1]),
            "world-space motion should continue after the damage freezes")
    require(np.all(np.diff([row[3] for row in support.audit]) >= 0),
            "persistent inset retreated")
    require(support.inset.max() > 0, "fixture failed to exercise the right support inset")
    force = contacts.force.sum(axis=1)
    require(force[198] > 500 and force[211] == 0 and force[240] > 500,
            "expected load, unload, and recontact windows")
    plastic = np.stack([states[f"p{i}"] for i in range(4)], axis=1)
    require(np.all(np.diff(plastic, axis=0) >= 0), "permanent roof travel retreated")
    np.testing.assert_allclose(plastic[-1].max(), .1197, rtol=0, atol=.0001)
    return {"fixture_vertices": len(body.position), "frozen_ticks": len(old_samples),
            "final_door_m": float(states.door[-1]), "final_roof_plastic_m": float(plastic[-1].max())}


def verify_history():
    old = json.loads((DATA / "nested-local.json").read_text())["rows"]
    require([row[0] for row in old] == list(range(480)), "old-damage rows do not cover all ticks")
    stable = old[84:]
    require(all(row[1] == 3839 for row in stable), "archive does not cover 3839 vertices")
    require(len({row[2] for row in stable}) == 1, "archived vertex digest changes after tick 83")
    require(old[0][2] != stable[0][2], "archived geometry did not deform")
    clearance = np.genfromtxt(DATA / "clearance.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(clearance["tick"], np.arange(480))
    np.testing.assert_allclose(np.min(clearance["min_z_after"]), .0005, rtol=0, atol=5e-7)
    np.testing.assert_allclose(np.max(clearance["max_right_yield"]), .291790, rtol=0, atol=1e-6)
    visibility = json.loads((DATA / "visibility-final.json").read_text())
    require(visibility["summary"]["old_hidden"] == list(range(30, 96)),
            "old marks should be occluded in the final 66 frames")
    return {"archived_vertices": 3839, "archived_frozen_ticks": len(stable),
            "main_camera_hidden_frames": len(visibility["summary"]["old_hidden"]),
            "historical_right_inset_mm": float(clearance["max_right_yield"].max()) * 1000}


def verify_sparks(states, contacts):
    rows = sparks(states, contacts)
    expected = np.loadtxt(DATA / "particles.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(rows, expected, rtol=6e-8, atol=1e-8)
    tick, corner = rows[:, :2].astype(int).T
    selected = contacts[tick, corner]
    require(len(rows) == 1355 and int(tick.min()) == 198, "particle count or start changed")
    require(np.all(selected.force > 500), "particle emitted without a loaded support")
    np.testing.assert_allclose(rows[:, 3:6], np.c_[selected.x, selected.y, np.maximum(.005, selected.z)],
                               rtol=0, atol=1e-10)
    require(len(trails(tick.min() - 1, rows)[0]) == 0, "trails appeared before birth")
    require(len(trails(520, rows)[0]) == 0, "expired particles remained visible")
    unloaded = contacts.copy()
    unloaded.force[:] = 500
    require(sparks(states, unloaded).shape == (0, 11), "threshold equality must suppress births")
    return {"recomputed_births": len(rows), "first_birth_tick": int(tick.min()),
            "unloaded_births": int(np.count_nonzero(selected.force <= 500))}, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=Path, help="write recomputed particle CSV to a new file")
    args = parser.parse_args()
    states, contacts = load_history(DATA)
    geometry = verify_geometry(states, contacts)
    history = verify_history()
    particle_summary, rows = verify_sparks(states, contacts)
    if args.particles:
        with args.particles.open("x") as stream:
            np.savetxt(stream, rows, delimiter=",", fmt="%.8g",
                       header=PARTICLE_COLUMNS, comments="")
    print(json.dumps({"geometry_fixture": geometry, "archive": history,
                      "particles": particle_summary}, indent=2))


if __name__ == "__main__":
    main()
