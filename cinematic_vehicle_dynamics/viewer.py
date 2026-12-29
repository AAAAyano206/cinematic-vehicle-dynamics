"""Draw inspection views directly from the simulation. No media inputs."""

import shutil
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np

from .rollover import CG, ROOF, Curb, curb_vertices, rotation

WHITE = (236, 240, 237)
DULL = (154, 146, 129)
A = (192, 226, 99)
B = (85, 158, 252)
ROAD = (39, 33, 26)
GRID = (59, 50, 39)
INK = (25, 20, 16)
GOLD = (66, 213, 255)
AA = cv.LINE_AA


def label(im, x, y, value, scale=0.55, color=WHITE, thick=1):
    cv.putText(im, str(value), (x, y), cv.FONT_HERSHEY_SIMPLEX, scale, color, thick, AA)


def polygon(im, points, fill, edge):
    pts = np.rint(points).astype(np.int32)
    if fill is not None:
        cv.fillConvexPoly(im, pts, fill, AA)
    cv.polylines(im, [pts], True, edge, 2, AA)


def frame(r, n):
    i = n * 10
    a, b, d = r.a[i], r.b[i], r.damage[i]
    im = np.full((720, 1280, 3), INK, np.uint8)
    label(im, 38, 46, "CVD   /   CONTACT LAB", 0.78, WHITE, 2)
    label(im, 454, 44, f"ROLL  {r.metrics['roll_hz']:,} Hz   /   OUTPUT  120 fps", 0.50, DULL)
    label(im, 1013, 48, f"{a[0]:05.3f} s    F{n:03d}", 0.78, A, 2)
    panel = im[78:478, 32:796]
    panel[:] = ROAD
    mid = (a[1:3] + b[1:3]) / 2
    zoom = min(56, 660 / (abs(a[1] - b[1]) + 5), 320 / (abs(a[2] - b[2]) + 3))

    def xy(x):
        return np.rint([382, 210] + (np.asarray(x) - mid) * [zoom, -zoom]).astype(np.int32)

    for x in range(int(mid[0]) - 22, int(mid[0]) + 22):
        cv.line(panel, xy([x, mid[1] - 12]), xy([x, mid[1] + 12]), GRID, 1, AA)
    for y in range(int(mid[1]) - 14, int(mid[1]) + 14):
        cv.line(panel, xy([mid[0] - 24, y]), xy([mid[0] + 24, y]), GRID, 1, AA)
    if r.config.curb:
        polygon(panel, xy(curb_vertices(Curb())[:4, :2]), (64, 111, 133), GOLD)
    for row, track, tint in [(b, r.b, B), (a, r.a, A)]:
        rot = rotation(*row[[3, 12, 13]])
        cv.polylines(panel, [xy(track[max(0, i - 960) : i + 1 : 5, 1:3])], False, tint, 2, AA)

        def project(vertices):
            return xy((np.array(vertices) @ rot.T)[:, :2] + row[1:3])

        base = np.array(
            [[x, y, -0.22] for x, y in [(-2.13, -0.93), (2.47, -0.93), (2.47, 0.93), (-2.13, 0.93)]]
        )
        upper = np.array(
            [[x, y, 0.83] for x, y in [(-1.3, -0.71), (0.8, -0.71), (0.8, 0.71), (-1.3, 0.71)]]
        )
        hull = cv.convexHull(project(np.vstack([base, upper])))[:, 0]
        polygon(panel, hull, tuple(int(c * 0.35) for c in tint), tint)
        if rot[2, 2] > 0:
            polygon(panel, project(upper), INK, tint)
        else:
            polygon(panel, project(base), INK, tint)
        cv.arrowedLine(
            panel, project([[1.0, 0, 0]])[0], project([[2.1, 0, 0]])[0], tint, 2, AA, tipLength=0.3
        )
    label(panel, 18, 27, "01   PLAN   /   adaptive scale", 0.5, DULL)
    label(panel, 495, 27, "A   TARGET", 0.5, A)
    label(panel, 630, 27, "B   STRIKER", 0.5, B)
    side = im[78:478, 812:1248]
    side[:] = ROAD
    label(side, 16, 27, "02   A   /   REAR CROSS-SECTION", 0.5, DULL)
    cv.line(side, (0, 313), (436, 313), DULL, 2, AA)
    roll = a[13]
    c, s = np.cos(roll), np.sin(roll)

    def section(y, z):
        return np.rint(
            [218 - 107 * (c * y - s * (z - CG)), 313 - 107 * (a[14] + CG + s * y + c * (z - CG))]
        ).astype(np.int32)

    polygon(
        side,
        [
            section(y, z)
            for y, z in [
                (-0.93, 0.28),
                (0.93, 0.28),
                (0.93, 0.83),
                (0.61, 1.42 - d[14]),
                (-0.61, 1.42 - d[15]),
                (-0.93, 0.83),
            ]
        ],
        (74, 82, 46),
        A,
    )
    for sign in [-1, 1]:
        polygon(
            side,
            [section(sign * y, z) for y, z in [(0.74, 0), (0.98, 0), (0.98, 0.66), (0.74, 0.66)]],
            INK,
            WHITE,
        )
    for j in range(4):
        pt = section(ROOF[j ^ 1, 1], ROOF[j ^ 1, 2] + CG - d[12 + j])
        cv.circle(side, pt, 6 if d[16 + j] > 0 else 3, GOLD if d[16 + j] > 0 else WHITE, -1, AA)
    label(side, 18, 351, f"ROLL   {np.degrees(roll):+06.1f} deg", 0.68, A, 2)
    label(side, 18, 382, f"SPEED  {np.linalg.norm(a[4:6]) * 3.6:05.1f} km/h", 0.6)
    for j, (name, col, color) in enumerate([("SIDE", 6, B), ("CURB", 11, GOLD), ("ROOF", 9, A)]):
        h = 538 + j * 52
        v = r.damage[:, col] / 1000
        label(im, 36, h, f"{name}   {v[i]:.1f} kN", 0.52, color)
        cv.line(im, (235, h), (945, h), GRID, 1)
        line = (
            np.stack((235 + 710 * r.damage[:, 0] / 4, h - 34 * v / max(1, v.max())), axis=1)
            .round()
            .astype("i4")
        )
        cv.polylines(im, [line], False, color, 1, AA)
    cv.line(
        im, (235 + round(710 * a[0] / 4), 492), (235 + round(710 * a[0] / 4), 654), WHITE, 1, AA
    )
    label(im, 995, 524, "PERMANENT SET", 0.53, DULL)
    label(im, 995, 567, f"DOOR   {d[5] * 1000:05.2f} mm", 0.6, B)
    label(im, 995, 605, f"ROOF   {d[8] * 1000:05.2f} mm", 0.6, A)
    label(
        im,
        36,
        697,
        "SIMULATION   /   1 m plan grid   +   roll-only section   /   load traces scaled independently",
        0.49,
        DULL,
    )
    return im


def render(result, folder):
    tool = shutil.which("ffmpeg")
    if not tool:
        raise RuntimeError("Install FFmpeg with libx264 for video output")
    out = Path(folder)
    out.mkdir(exist_ok=True, parents=True)
    cmd = [
        tool,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        "1280x720",
        "-framerate",
        "120",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out / "diagnostic.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for n in range(480):
            process.stdin.write(frame(result, n).tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError("video encoding failed")
    subprocess.run(
        [
            tool,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(out / "diagnostic.mp4"),
            "-c:v",
            "copy",
            "-bsf:v",
            "setts=pts=PTS*5:dts=DTS*5:duration=DURATION*5",
            "-video_track_timescale",
            "15360",
            "-movflags",
            "+faststart",
            str(out / "diagnostic-slow.mp4"),
        ],
        check=True,
    )
