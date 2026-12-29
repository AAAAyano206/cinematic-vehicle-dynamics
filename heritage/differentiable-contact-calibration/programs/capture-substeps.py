#!/usr/bin/env python3
"""Replay unmodified Spindle dynamics and capture 1,440 Hz roof contacts.

The source solver is imported read-only.  Wrapping ``mj_contactForce`` records
the same forces that the solver consumes without adding a force or changing a
state.  The replay summary must match the published four-second parent before
the trace is accepted.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np

import hook


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "data/replay-parent.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    original = hook.world.mj.mj_contactForce
    roof = np.zeros((5760, 4), dtype="f8")
    peaks = np.zeros_like(roof)
    calls = np.zeros((5760, 4), dtype="u2")

    def capture(model, data, contact_id, result):
        original(model, data, contact_id, result)
        contact = data.contact[contact_id]
        names = {model.geom(int(contact.geom1)).name, model.geom(int(contact.geom2)).name}
        if "road" not in names:
            return
        rails = [int(name[4:]) for name in names if name.startswith("rail")]
        if len(rails) != 1:
            return
        step = int(np.clip(round(float(data.time) * 1440.0) - 1, 0, 5759))
        pillar = rails[0]
        normal = max(float(result[0]), 0.0)
        roof[step, pillar] += normal
        peaks[step, pillar] = max(peaks[step, pillar], normal)
        calls[step, pillar] += 1

    hook.world.mj.mj_contactForce = capture
    parent = json.loads(PARENT.read_text())
    try:
        with tempfile.TemporaryDirectory(dir=output_dir) as work:
            replay = hook.sample(parent["inputs"], Path(work))
    finally:
        hook.world.mj.mj_contactForce = original
    # Use the solver's rounded public summary as a strict replay identity check.
    assert replay == parent, (replay, parent)

    with (output_dir / "roof-loads-1440.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["step", "time_s", "f0_N", "f1_N", "f2_N", "f3_N",
                         "peak0_N", "peak1_N", "peak2_N", "peak3_N",
                         "calls0", "calls1", "calls2", "calls3"])
        for step in range(5760):
            writer.writerow([step, step / 1440.0, *roof[step], *peaks[step], *calls[step]])
    summary = {
        "source_solver": "programs/hook.py",
        "source_replay_matches_parent_summary": True,
        "steps": 5760,
        "nonzero_step_pillars": int(np.count_nonzero(roof)),
        "first_active_step": int(np.flatnonzero(roof.sum(1) > 0)[0]),
        "last_active_step": int(np.flatnonzero(roof.sum(1) > 0)[-1]),
        "max_instantaneous_N": roof.max(0).tolist(),
        "mean_of_substeps_N": roof.reshape(480, 12, 4).mean(1).max(0).tolist(),
    }
    (output_dir / "substep-capture.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
