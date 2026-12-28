"""Run local shell and old-chart comparisons without importing CUDA stage3."""
import argparse
import ast
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import torch

import shell


def geometry():
    corner = (shell.CORNER * 2**-0.5)
    expected = np.array((shell.HALF_WIDTH - shell.CORNER + corner, .44,
                         shell.HALF_LENGTH - shell.CORNER + corner))
    hit = shell.raycast(expected + [2, 0, 2], [-1, 0, -1])
    np.testing.assert_allclose(hit[1], expected)
    np.testing.assert_allclose(hit[2], [2**-0.5, 0, 2**-0.5])
    np.testing.assert_allclose(shell.raycast((3, .50, 0), (-1, 0, 0))[1], [.93, .50, 0])
    np.testing.assert_allclose(shell.raycast((0, .50, 5), (0, 0, -1))[1], [0, .50, 2.30])
    np.testing.assert_allclose(shell.raycast((0, .50, -5), (0, 0, 1))[1], [0, .50, -2.30])
    np.testing.assert_allclose(shell.raycast((0, .50, 0), (1, 0, 0))[0], .93)
    assert shell.raycast((3, .50, 0), (1, 0, 0)) is None
    for axle in shell.AXLES:
        for x in (-3, 3):
            assert shell.raycast((x, .50, axle), (-x, 0, 0)) is None
        hit = shell.raycast((0, .45, axle), (0, 1, 0))
        np.testing.assert_allclose(hit[1:], ([0, .725, axle], [0, -1, 0]))
        assert not shell.inside([0, .50, axle])
        assert shell.inside([0, .75, axle])
    vertex, face = shell.mesh()
    assert shell.inside(vertex).all()
    edge_use = Counter((a, b) for tri in face for a, b in zip(tri, np.roll(tri, -1)))
    assert all(n == 1 and edge_use[(b, a)] == 1 for (a, b), n in edge_use.items())
    a, b, c = np.moveaxis(vertex[face], 1, 0)
    assert (np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-12).all()
    assert np.einsum('ij,ij->', a, np.cross(b, c)) > 0
    # Confirm the continuous ray surface and exported mesh agree away from seams.
    for z in np.linspace(-2.1, 2.1, 21):
        hit = shell.raycast((0, 3, z), (0, -1, 0))
        assert shell.inside(hit[1])
        assert not shell.inside(hit[1] + hit[2] * .001)
    return {"vertices": len(vertex), "triangles": len(face), "paired_oriented_edges": len(edge_use) // 2}


def load_definitions(data):
    names = {"project", "rays", "chart", "pose", "sat", "smooth"}
    parsed = ast.parse((data / "render.py").read_text())
    selected = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name in names]
    old_depth = copy.deepcopy(next(node for node in selected if node.name == "chart"))
    old_depth.name = "chart_depth"
    old_depth.body[-1].value = ast.copy_location(ast.Name(id="dep", ctx=ast.Load()), old_depth.body[-1].value)
    selected.append(old_depth)
    env = {"np": np, "t": torch, "math": math, "gain": 1., "stage": 6}
    exec(compile(ast.Module(body=selected, type_ignores=[]), "stage3-definitions", "exec"), env)
    trace = np.loadtxt(data / "6.csv", delimiter=",", skiprows=1)
    trace = np.array([np.interp(np.arange(481) / 120., trace[:, 0], row) for row in trace.T]).T
    trace[:, 1] += .168 * np.cos(trace[:, 3])
    trace[:, 2] += .168 * np.sin(trace[:, 3])
    acc = np.gradient(trace[:, 4]) * 120 - trace[:, 5] * trace[:, 6]
    env.update(trace=trace, brake=np.convolve(np.clip((-acc - 1) / 2, 0, 1), np.ones(11) / 11, "same"))
    return env


def sample_mask(mask, u, v):
    return torch.nn.functional.grid_sample(
        mask, torch.stack((u * (2 / 1535) - 1, v * (2 / 1023) - 1), -1)[None],
        align_corners=True,
    )[0, 0] > .5


def camera_comparison(data, preview_path):
    env = load_definitions(data)
    camera_params = json.loads((data / "cams.json").read_text())
    result = {}
    previews = []
    for view in (2, 4):
        base = camera_params[str(view)]
        env.update(view=view, base=base, P0=env["project"](base))
        source_mask = np.array(Image.open(data / f"body{view:02}.png").convert("L"))
        mask = torch.tensor(source_mask / 255., dtype=torch.float32)[None, None]
        model = SimpleNamespace(**env)
        before = model.chart
        assert shell.install(model) is before
        samples = []
        frames = [("source", model.P0, 1024, 1536)]
        frames += [(frame, env["pose"](frame)[1], 720, 1280) for frame in (0, 120, 240, 360, 479)]
        for frame, camera, h, w in frames:
            env["y"], env["x"] = torch.meshgrid(torch.arange(0, h, 2, dtype=torch.float32),
                                                torch.arange(0, w, 2, dtype=torch.float32), indexing="ij")
            old_u, old_v = before(camera)
            new_u, new_v = model.chart(camera)
            eye, direction = model.rays(camera)
            ray_norm = sum(component.square() for component in direction).sqrt()
            depth_change = (shell.depth(eye, direction) - env["chart_depth"](camera)).abs() * ray_norm
            old = sample_mask(mask, old_u, old_v)
            new = sample_mask(mask, new_u, new_v)
            both = old & new
            valid = new_u != -2048
            displacement = torch.hypot(old_u - new_u, old_v - new_v)
            item = {
                "frame": frame,
                "old_visible": old.sum().item(),
                "new_visible": new.sum().item(),
                "shell_hits": valid.sum().item(),
                "raw_shell_vs_old_mask_iou": round(((valid & old).sum() / (valid | old).sum()).item(), 4),
                "mask_iou": round((both.sum() / (old | new).sum()).item(), 4),
                "uv_delta_px_p50_p95": [round(n, 3) for n in
                    torch.quantile(displacement[both], torch.tensor([.5, .95])).tolist()],
                "ray_depth_delta_m_p50_p95": [round(n, 3) for n in
                    torch.quantile(depth_change[both], torch.tensor([.5, .95])).tolist()],
            }
            if frame == "source":
                coverage = torch.tensor(source_mask[::2, ::2] > 127)
                item["analytic_support_recall"] = round(((coverage & valid).sum() / coverage.sum()).item(), 4)
                item["source_uv_identity_max_px"] = round(torch.hypot(
                    new_u[valid] - env["x"][valid], new_v[valid] - env["y"][valid]).max().item(), 6)
                assert item["source_uv_identity_max_px"] < .01
                assert item["analytic_support_recall"] > .80
            assert new.any() and old.any()
            if preview_path and frame == 240:
                pixels = np.full((*old.shape, 3), (22, 29, 38), dtype=np.uint8)
                pixels[valid] = (83, 103, 123)
                pixels[both] = (219, 226, 232)
                pixels[old & ~new] = (253, 173, 99)
                pixels[new & ~old] = (87, 214, 178)
                previews.append((view, Image.fromarray(pixels)))
            samples.append(item)
        result[f"{view:02}"] = samples
    if preview_path:
        save_preview(previews, preview_path)
    return result


def save_preview(previews, path):
    width, height = previews[0][1].size
    canvas = Image.new("RGB", (width, (height + 24) * len(previews) + 68), (22, 29, 38))
    draw = ImageDraw.Draw(canvas)
    for row, (view, panel) in enumerate(previews):
        y = row * (height + 24)
        draw.text((15, y + 8), f"View {view:02d} / Stage 6 / F240", fill=(219, 226, 232))
        canvas.paste(panel, (0, y + 24))
    y = (height + 24) * len(previews) + 11
    legend = [
        ((83, 103, 123), "Shell only, outside both mapped masks"),
        ((219, 226, 232), "Old and new photo masks overlap"),
        ((253, 173, 99), "Old photo mask only"),
        ((87, 214, 178), "New photo mask only"),
    ]
    for index, (color, label) in enumerate(legend):
        x = 15 + (index % 2) * 310
        row_y = y + (index // 2) * 24
        draw.rectangle((x, row_y, x + 12, row_y + 12), fill=color)
        draw.text((x + 19, row_y), label, fill=(219, 226, 232))
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".runtime/recheck/stage3"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--obj", type=Path)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = time.monotonic()
    records = {
        "geometry": geometry(),
        "comparison": camera_comparison(args.data, args.preview),
        "stride_px": 2,
        "inputs_sha256": {
            name: hashlib.sha256((args.data / name).read_bytes()).hexdigest()
            for name in ("render.py", "cams.json", "6.csv", "body02.png", "body04.png")
        },
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    if args.obj:
        shell.export_obj(args.obj)
    records["wall_seconds"] = round(time.monotonic() - start, 3)
    report = json.dumps(records, indent=2) + "\n"
    if args.out:
        args.out.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
