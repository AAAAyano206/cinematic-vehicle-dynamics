"""Check the archived contact evidence, optionally comparing fresh replays."""
import argparse
import json
from pathlib import Path

import numpy as np

from switchyard.physics.validate import validate

DATA = Path(__file__).resolve().parent / "data"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(directory, name):
    path = directory / f"{name}.csv"
    return np.genfromtxt(path if path.exists() else path.with_suffix(".csv.gz"),
                         names=True, delimiter=",").view(np.recarray)


def spindle_metrics(directory):
    states = table(directory, "states")
    contacts = table(directory, "contacts").reshape(480, 4)
    changes = table(directory, "yield")
    require(np.array_equal(states.tick, np.arange(480)), "missing state ticks")
    require(np.array_equal(contacts.tick, np.broadcast_to(states.tick[:, None], (480, 4))),
            "contact clock differs from state clock")
    require(np.array_equal(contacts.id, np.broadcast_to(np.arange(4), (480, 4))),
            "expected four ordered supports at each tick")
    forces = np.stack([states[f"n{i}"] for i in range(4)], axis=1)
    np.testing.assert_allclose(contacts.force, forces, rtol=0, atol=1e-8)
    for i, gate in enumerate(("side", "r0", "r1", "r2", "r3")):
        travel = changes["ds" if i == 0 else f"d{i - 1}"]
        require(not np.any((travel > 0) & (changes[gate] == 0)), "yield without load")
    for i in range(2):
        require(np.all(states[f"force{i}"][states[f"len{i}"] <= 9.2] == 0),
                "a slack cable pulls")
    require(np.ptp(states.door[84:]) < 1e-8 and np.all(np.diff(states.door) >= 0),
            "door damage changes after lock or retreats")

    def window(force):
        ticks = np.flatnonzero(force > 500)
        return (ticks[[0, -1]] / 5).tolist() if len(ticks) else []

    return {
        "side": window(states.side),
        "trip": window(states.kerb),
        "roof": window(forces.sum(axis=1)),
        "final_roll_deg": float(np.rad2deg(np.unwrap(states.roll))[-1]),
        "door_mm": 1000 * float(states.door[-1]),
        "roof_plastic_mm": [1000 * float(states[f"p{i}"][-1]) for i in range(4)],
        "longitudinal_travel_m_ticks_240_to_475": float(states.y[475] - states.y[240]),
    }


def verify_spindle(root, expected):
    result = {
        "active": spindle_metrics(root / "active"),
        "without_kerb": spindle_metrics(root / "without-kerb"),
    }
    for label, metrics in result.items():
        ref = expected[label]
        for key in ("side", "trip", "roof"):
            np.testing.assert_allclose(metrics[key], ref[key], rtol=0, atol=.2)
        np.testing.assert_allclose(metrics["final_roll_deg"], ref["roll"][-1], rtol=0, atol=.5)
        np.testing.assert_allclose(metrics["door_mm"], ref["door_mm"], rtol=0, atol=.2)
        np.testing.assert_allclose(metrics["roof_plastic_mm"], ref["roof_mm"], rtol=0, atol=.2)
    active = result["active"]
    require(active["side"][0] < active["trip"][0] < active["roof"][0],
            "side strike, trip and roof strike are out of order")
    np.testing.assert_allclose(active["longitudinal_travel_m_ticks_240_to_475"], expected["slide_m"],
                               rtol=0, atol=.05)
    return result


def verify_switchyard(root):
    result = validate(root / "state.npz", root / "events.json", root / "audit.json")
    require(result["passed"], f"Switchyard checks failed: {result['checks']}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spindle", type=Path, default=DATA / "spindle")
    parser.add_argument("--switchyard", type=Path, default=DATA / "switchyard")
    args = parser.parse_args()
    expected = json.loads((DATA / "spindle/chosen.json").read_text())
    print(json.dumps({
        "spindle": verify_spindle(args.spindle, expected),
        "switchyard": verify_switchyard(args.switchyard),
    }, indent=2))


if __name__ == "__main__":
    main()
