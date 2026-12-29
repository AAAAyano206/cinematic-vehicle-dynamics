"""Validate the release films, the timing of every packet and its payload hash."""

import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def inspect(path, fps):
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_packets",
                "-show_streams",
                "-show_entries",
                "stream=width,height,avg_frame_rate,nb_frames,duration,time_base:packet=pts,data_hash",
                "-show_data_hash",
                "sha256",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    (stream,) = info["streams"]
    assert (stream["width"], stream["height"]) == (1280, 720)
    assert Fraction(stream["avg_frame_rate"]) == fps
    assert int(stream["nb_frames"]) == 480 and float(stream["duration"]) == 480 / fps
    packets = info["packets"]
    assert len(packets) == 480
    pts = sorted(int(p["pts"]) * Fraction(stream["time_base"]) for p in packets)
    assert pts == [Fraction(i, fps) for i in range(480)]
    return dict(
        fps=fps,
        frames=480,
        duration_s=480 / fps,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    ), [p["data_hash"] for p in packets]


def check():
    records = {}
    for name in ("rear", "side", "rollover", "diagnostic"):
        original = ROOT / "media" / (name + ".mp4")
        slow = ROOT / "media" / (name + "-slow.mp4")
        records[original.name], a = inspect(original, 120)
        records[slow.name], b = inspect(slow, 24)
        assert a == b, name
    return records


if __name__ == "__main__":
    manifest = ROOT / "evidence/media.json"
    records = check()
    if manifest.exists():
        assert records == json.loads(manifest.read_text())
    print(json.dumps(records, indent=2))
