"""Recompute Cushion from its original starting state and audit frame geometry."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

from build_kernel import BASE, source


HERE = Path(__file__).resolve().parent
PRESETS = {
    "first": (.080, .078, .014, 5.0, 0.0),
    "mild": (.092, .078, .017, 3.0, 0.0),
    "roof": (0., 0., .014, 5.0, 0.0),
    "tire": (.087, .078, 0., 1.0, 0.0),
    "control": (0., 0., 0., 1.0, 0.0),
    "soft1": (.090, .080, .014, 5.0, 0.10),
    "soft2": (.078, .072, .014, 5.0, 0.30),
    "soft3": (.070, .072, .014, 5.0, 1.00),
    "road": (.085, 0., .014, 5.0, 0.60),
    "road90": (.090, 0., .012, 3.0, 0.0),
    "road98": (.098, 0., .012, 3.0, 0.0),
    "road104": (.104, 0., .012, 3.0, 0.0),
    "road108": (.108, 0., .012, 3.0, 0.0),
    "road100-top": (.100, 0., .016, 2.3, 0.0),
    "roof3": (0., 0., .012, 3.0, 0.0),
    "road105-softroof": (.105, 0., .016, 2.0, 0.0),
    "road106-softroof": (.106, 0., .016, 2.0, 0.0),
    "road107-softroof": (.107, 0., .016, 2.0, 0.0),
    "road108-softroof": (.108, 0., .016, 2.0, 0.0),
    "road108-curb86": (.108, .086, .016, 2.0, 0.0),
    "road108-curb85": (.108, .085, .016, 2.0, 0.0),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(path):
    sys.path.insert(0, str(BASE / "witness"))
    import witness

    data, _, nodes, _ = witness.load(path, BASE / "scan.json", True)
    _, _, _, _, _, roof, _, gaps, _, _ = witness.geometry(
        data, nodes, witness.curb(witness.HEIGHT)
    )
    output = {}
    for name, values in (("tread_road", gaps[..., 2]), ("tread_curb", gaps[..., 3]),
                         ("roof", roof[..., 2])):
        spot = tuple(int(i) for i in np.unravel_index(values.argmin(), values.shape))
        output[name] = {
            "min_mm": float(values[spot] * 1000),
            "frame": spot[0],
            "car": "AB"[spot[1]],
            "site": spot[2] if name == "roof" else witness.NAMES[spot[2]],
        }
    return output


def normalize(result):
    """Separate measurements from settings for the inherited cross-rate audit."""
    keys = ("inverted_from", "total_mm", "elastic_mm", "work_j", "mechanical_audit",
            "geometry", "motion_sha256")
    result["metrics"] = {key: result.pop(key) for key in keys}
    return result


def run(preset, hz, destination):
    start = time.monotonic()
    baseline = json.loads((BASE / "cushion/solve.json").read_text())
    with tempfile.TemporaryDirectory(prefix=".scratch-", dir=HERE) as scratch:
        work = Path(scratch)
        kernel = work / "kernel.cpp"
        kernel.write_text(source())
        os.environ.update(VEHICLE_KERNEL=str(kernel), COUPLED_WORK=str(work))
        cmd_cache = BASE.parents[1] / ".runtime/coupled" / f"cmd-{baseline['gain']}.npz"
        if cmd_cache.is_file():
            shutil.copyfile(cmd_cache, work / cmd_cache.name)
        sys.path.insert(0, str(BASE / "code"))
        import model

        settings = model.kernel.contact_limits
        settings.argtypes = [ctypes.c_double] * 5
        settings.restype = None
        settings(*PRESETS[preset])
        keys = (*model.default, "gain", "steer", "pedal", "speed", "height")
        result = model.run("simulation", hz=hz, **{key: baseline[key] for key in keys})
        motion = work / "simulation/motion.npz"
        instant = measure(motion)
        comparison = {key: result[key] for key in ("events", "inverted_m", "inverted_from",
                                                   "b_roll", "peak", "set_change")}
        result.update(kernel="contact-layer128", preset=preset,
                      constraints=dict(zip(("road_depth_m", "curb_depth_m", "roof_knee_m",
                                            "roof_stiffness_ratio", "tread_penalty"), PRESETS[preset])),
                      geometry=instant, source_sha256=digest(kernel),
                      motion_sha256=digest(motion),
                      command_sha256=digest(work / f"cmd-{baseline['gain']}.npz"),
                      seconds=time.monotonic() - start)
        output = HERE / destination
        output.mkdir()
        shutil.copyfile(motion, output / "motion.npz")
        (output / "solve.json").write_text(json.dumps(normalize(result), indent=2, allow_nan=False) + "\n")
        print(json.dumps(comparison | instant | {"seconds": result["seconds"]}), flush=True)


if __name__ == "__main__":
    preset, hz, destination = sys.argv[1:]
    if Path(destination).name != destination or (HERE / destination).exists():
        raise ValueError("destination must be a new directory name under solver/")
    run(preset, int(hz), destination)
