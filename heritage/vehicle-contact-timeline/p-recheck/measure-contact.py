#!/usr/bin/env python3
"""Audit existing side-impact takes and solve a local diagnostic camera (CPU only)."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import runpy

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
ROOT = RESEARCH.parent
P4 = RESEARCH / "2026-12-28-tandem"
P5 = RESEARCH / "2026-12-28-crush"
P6 = RESEARCH / "2026-12-28-rupture"
W, H, FPS = 1280, 720, 120
HEIGHTS = (.40, .575, .75)
REFERENCE_HEIGHT = HEIGHTS[1]
ALPHA = .55
# Evidence scales. Ray tolerance limits false occlusion from discretizing the hull.
RAY_TOLERANCE = .015
EDGE_TOLERANCE = 5.
OPENING_MIN = 4.
OFFSETS = (-3, -1, 0, 2, 8)
COLORS = ((220, 185, 85), (75, 150, 250))

TAKES = {
    "p4-turn": (P4 / "p4-5b/normal", P4 / "compliance/events.json", 10),
    "p4-failure-r": (P4 / "p4-5b/takes/failure-r", P4 / "compliance/events.json", 10),
    "p5-door": (P5 / "p5-sd/normal", P5 / "strike/strike.json", 15),
    "p5-nohit": (P5 / "p5-sd/takes/nohit", P5 / "strike/strike.json", 15),
    "p6-stress": (P6 / "p6-4/takes/stress", P6 / "search/events.json", 20),
    "p6-cross": (P6 / "p6-4/takes/cross", P6 / "search/events.json", 20),
    "p6-clear": (P6 / "p6-5r/normal", P6 / "search/events.json", 20),
    "p6-open": (P6 / "p6-5r/takes/open-0", P6 / "search/events.json", 20),
    "p6-rim": (P6 / "p6-5r/takes/rim", P6 / "search/events.json", 20),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def smooth(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)


def project(matrix, xyz):
    result = np.asarray(xyz) @ matrix[:, :3].T + matrix[:, 3]
    return result[..., :2] / result[..., 2:], result[..., 2]


def camera(az, distance, height, focal, aim, principal, roll=0.):
    yaw = np.radians(az)
    eye = np.array([np.sin(yaw)*distance, height, np.cos(yaw)*distance])
    right = np.array([np.cos(yaw), 0, -np.sin(yaw)])
    forward = np.array([0, aim, 0]) - eye
    forward /= np.linalg.norm(forward)
    rotation = np.array([right, np.cross(forward, right), forward])
    c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ rotation
    intrinsic = np.array([[focal, 0, principal[0]], [0, focal, principal[1]], [0, 0, 1]])
    return intrinsic @ np.column_stack([rotation, -rotation @ eye])


def renderer_transform(car, origin, heave):
    c, s = math.cos(car["yaw"]), math.sin(car["yaw"])
    g = np.array([[c, 0, s, car["Y"]-origin[1]], [0, 1, 0, 0],
                  [-s, 0, c, car["X"]-origin[0]], [0, 0, 0, 1.]])
    cr, sr = math.cos(car["roll"]), math.sin(car["roll"])
    cp, sp = math.cos(car["pitch"]), math.sin(car["pitch"])
    rotation = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array(
        [[1, 0, 0], [0, cp, sp], [0, -sp, cp]])
    g[:3, 3] += g[:3, :3] @ (np.array([0, .48+heave, 0])-rotation @ [0, .48, 0])
    g[:3, :3] = g[:3, :3] @ rotation
    return g


def read_chart_inputs(folder):
    known = json.loads((P5 / "engine/inputs.json").read_text())
    wanted = ["cams.json", "body.png"]
    for view in (2, 4):
        wanted += [f"{kind}{view:02}.{'json' if kind == 'wheels' else 'png'}"
                   for kind in ("body", "tire", "wheels")]
    hashes = {name: digest(folder / name) for name in wanted}
    for name, value in hashes.items():
        if value != known[name]:
            raise ValueError(f"Prepared source differs from P5 input manifest: {name}")
    masks = {}
    yy, xx = np.mgrid[:1024, :1536]
    for view in (2, 3, 4):
        if view == 3:
            body = np.zeros((1024, 1536), np.uint8)
            body[440:865, 150:1390] = cv.imread(str(folder / "body.png"), 0)
            tire = np.zeros_like(body)
            wheels = [{"outer": [399, 750, 89, 89, 0]}, {"outer": [1139, 749, 89, 89, 0]}]
        else:
            body, tire = [cv.imread(str(folder / f"{k}{view:02}.png"), 0) for k in ("body", "tire")]
            wheels = json.loads((folder / f"wheels{view:02}.json").read_text())
        for wheel in wheels:
            cx, cy, rx, ry, deg = wheel["outer"]
            angle = np.radians(deg)
            u, v = xx-cx, yy-cy
            rad = np.hypot((np.cos(angle)*u+np.sin(angle)*v)/rx,
                           (np.cos(angle)*v-np.sin(angle)*u)/ry)
            body[((rad < 1.045) | (tire > 100)) & (yy < cy+.45*ry) & (abs(u) < rx*2)] = 255
        masks[view] = body.astype(np.float32)/255.
    cams = {}
    for view, parameters in json.loads((folder / "cams.json").read_text()).items():
        az, distance, height, focal, aim, shift, roll = parameters
        cams[int(view)] = camera(az, distance, height, focal, aim, (768+shift, 512), roll)
    return masks, cams, hashes


def side_warp(x, y, z, car, index, stage, gain, struct):
    """The side-only material-coordinate warp from strike.py / linked.py / final.py."""
    stroke, station = car.get("pad_shortening_m", 0), car.get("station_m", 0)
    plastic = car.get("plastic_m", 0)
    if not stroke or (stage == 15 and index == 1):
        return x, y, z
    if index == 0:
        q = z - station
        gate = smooth((y-.22)/.19)*smooth((.96-y)/.22)
        gate *= smooth((np.hypot(z+1.4, y-.33)-.396)/.115)
        a = (stroke/.056 if stage == 15 else min(1.3, stroke/.040))*gain
        if struct is not None:
            pillar, sill = struct[3:5]
            crown = np.exp(-((q-.11)/.32)**2-((y-.73-.19*q)/.145)**2)
            hem = np.exp(-(q/.47)**2-((y-.30+.08*q)/.108)**2)
            x = x+gate*(pillar*crown+sill*hem)
            y = y+gate*(.64*pillar*crown-.43*sill*hem)
        groove = y-.602-.146*q
        pocket = gate*np.exp(-((q-.082)/.33)**2-(groove/.227)**2)
        line = np.exp(-(groove/.047)**2)*pocket
        return x+stroke*pocket, y+.045*a*line-.041*a*pocket, z+.042*a*pocket*np.sin(q*9)
    stroke *= .12
    a = min(1.15, plastic/.075*.19)*gain
    core = smooth((z-1.78)/max(.28, .52-stroke))
    skin = y
    span = smooth((z-1.10)/.29)*smooth((2.12-z)/.31)
    lid = smooth((y-.695)/.189)*smooth((1.17-y)/.19)
    crease = z-1.63-.07*(y-.77)-.055*(x-.88)
    tent = np.clip(1.-np.sqrt(crease**2+.0008)/.246, 0, 1)
    lift = .075*tent*span*lid*a*.45
    pushed = smooth((z-1.815)/.21)*smooth((y-.28)/.19)*smooth((.84-y)/.135)
    drop = .029*pushed+core*smooth((.40-y)/.19)*.061
    y = y-lift+a*drop
    zz = z-.019*a*tent*lid*span
    profile = np.exp(-((z-station)/.246)**2-((y-.54)/.17)**2)
    zz += plastic*.066*profile+stroke*core*smooth((1.08-y)/.34)
    protect = smooth((np.hypot(z-1.4, skin-.337)-.403)/.10)
    return x+plastic*.14*profile, skin+protect*(y-skin), z+protect*(zz-z)


def chart_mask(matrix, transform, pixels, inputs, view, car, index, stage, gain, struct):
    mask, p0 = inputs
    inverse = np.linalg.inv((matrix @ transform)[:, :3])
    eye = -inverse @ (matrix @ transform)[:, 3]
    rays = pixels @ inverse.T
    dx, dy, dz = np.moveaxis(rays, -1, 0)
    cx, cy, cz = eye
    depth = (.885-cx)/np.minimum(dx, -.06)
    if view != 3:
        sign = 1 if view == 2 else -1
        depth = np.maximum(depth, (2.24-cz*sign)/np.minimum(dz*sign, -.08))
    depth += .29*smooth((cy+depth*dy-.9)/.48)
    x, y, z = np.moveaxis(eye+depth[..., None]*rays, -1, 0)
    x, y, z = side_warp(x, y, z, car, index, stage, gain, struct)
    if view == 3:
        z = z-.08351*smooth((z-1.764)/.536)+.01667*smooth((-z-1.764)/.536)
    uv, _ = project(p0, np.stack([x, y, z], axis=-1))
    alpha = cv.remap(mask, uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32),
                     cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT)
    alpha = .76*alpha+.24*cv.blur(alpha, (3, 3), borderType=cv.BORDER_CONSTANT)
    return alpha, depth


def raster_pixels(x0, y0, x1, y1, step=1):
    x, y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return np.stack([x, y, np.ones_like(x)], axis=-1)


def mask_metrics(alpha, depth, pixels, uv, target_depth, matrix):
    hard = alpha > ALPHA
    outline = np.logical_and(hard, ~cv.erode(hard.astype("uint8"), np.ones((3, 3), "uint8")).astype(bool))
    sample = np.rint((uv-pixels[0, 0, :2])/(pixels[0, 1, 0]-pixels[0, 0, 0])).astype(int)
    ix, iy = sample
    nearest = pixels[outline][:, :2]
    data = {"target_alpha": float(alpha[iy, ix]), "nearest_outline_px": None}
    if len(nearest):
        xy = nearest[np.argmin(np.sum((nearest-uv)**2, axis=1))]
        u, v = np.rint((xy-pixels[0, 0, :2])/(pixels[0, 1, 0]-pixels[0, 0, 0])).astype(int)
        edge = depth[v, u]
        inv = np.linalg.inv(matrix[:, :3])
        edge_3d = inv @ (edge*np.r_[xy, 1.] - matrix[:, 3])
        target_3d = inv @ (target_depth*np.r_[uv, 1.] - matrix[:, 3])
        inside = hard[iy, ix]
        separation = target_depth-depth[iy, ix] if inside else None
        data.update(nearest_outline_px=float(np.linalg.norm(xy-uv))*(-1 if inside else 1),
                    outline_xy=xy.tolist(), outline_delta_uv_px=(xy-uv).tolist(),
                    outline_delta_xyz_m=(edge_3d-target_3d)[[2, 0, 1]].tolist(),
                    ray_occluder_depth_m=None if separation is None else float(separation),
                    is_in_front_of_world_point=bool(separation is not None and separation > RAY_TOLERANCE))
    return data, hard, outline


def world_position(row, station, origin, height):
    c, s = math.cos(row[3]), math.sin(row[3])
    long, lateral = station
    x = row[1]+c*long-s*lateral
    y = row[2]+s*long+c*lateral
    return np.array([y-origin[1], height, x-origin[0]])


def logged_cg(car, correction):
    c, s = math.cos(car["yaw"]), math.sin(car["yaw"])
    return np.array([0., car["X"]-correction*c, car["Y"]-correction*s, car["yaw"]])


def recover_hit_pose(tracks, event):
    hit = event["t"]
    exact = np.stack([np.array([np.interp(hit, tr[:, 0], tr[:, k]) for k in range(tr.shape[1])])
                      for tr in tracks])
    # The event gives the exact planar pose anchor. Only yaw and suspension
    # need interpolation between adjacent 1200 Hz records.
    for i, key in enumerate("ab"):
        offset = world_position(np.r_[0, 0, 0, exact[i, 3]], event[f"contact_{key}_body_m"], [0, 0], 0)
        exact[i, 1:3] = [event["x"]-offset[2], event["y"]-offset[0]]
    return exact


def take_positions(log, event, index, tracks, correction):
    f = log["frames"][index]
    origin = np.array(f["origin"])
    cars = [f["a"], f["b"]]
    rows = tracks[:, index*10]
    heaves = rows[:, 14]
    if np.max(np.abs(np.array([logged_cg(c, correction)[1:4] for c in cars])-rows[:, 1:4])) > 1e-7:
        raise RuntimeError("Physics trace and render log disagree")
    stations = [event["contact_a_body_m"], event["contact_b_body_m"]]
    points = np.array([world_position(row, station, origin, REFERENCE_HEIGHT)
                       for row, station in zip(rows, stations)])
    return f, origin, cars, rows, heaves, points


def evidence_for_take(name, source, inputs, track20, structure, solver, dst):
    stem, event_file, number = source
    event = json.loads(event_file.read_text())[str(number)][0]
    log_path = stem.with_suffix(".json.gz")
    log = json.loads(gzip.decompress(log_path.read_bytes()))
    movie = stem.with_suffix(".mp4")
    view = log["view"]
    masks, cams, _ = inputs
    tracks = track20
    if number != 20:
        suffix = "-off" if name == "p4-failure-r" else ""
        tracks = np.stack([np.loadtxt(event_file.parent/f"{number}{k}{suffix}.csv", delimiter=",",
                                      skiprows=1) for k in "ab"])
    first = math.ceil(event["t"]*FPS)
    capture = cv.VideoCapture(str(movie))
    if (not capture.isOpened() or int(capture.get(cv.CAP_PROP_FRAME_COUNT)) != 480
            or abs(capture.get(cv.CAP_PROP_FPS)-FPS) > .001):
        raise RuntimeError(f"Expected 480 source frames at 120 fps: {movie.name}")
    results, snapshots = [], []
    try:
        for offset in OFFSETS:
            i = first+offset
            capture.set(cv.CAP_PROP_POS_FRAMES, i)
            ok, frame = capture.read()
            if not ok or frame.shape[:2] != (H, W):
                raise RuntimeError(f"Unable to decode {name} F{i}")
            f, origin, cars, rows, heaves, points = take_positions(
                log, event, i, tracks, solver.AXLE_MIDPOINT)
            p = np.array(f["camera"])
            center = points.mean(0)
            uv, _ = project(p, center)
            origin_px = np.rint(uv).astype(int)
            radius = 192
            x0, y0 = np.maximum(0, origin_px-radius)
            x1, y1 = np.minimum([W, H], origin_px+radius)
            pixels = raster_pixels(x0, y0, x1, y1)
            alphas, depths = zip(*(chart_mask(
                p, renderer_transform(car, origin, heave), pixels, (masks[view], cams[view]),
                view, car, j, number, log.get("gain", 1), structure[i*10] if number == 20 else None)
                for j, (car, heave) in enumerate(zip(cars, heaves))))
            by_height = []
            for height in HEIGHTS:
                target = np.array([center[0], height, center[2]])
                q, depth = project(p, target)
                measures = [mask_metrics(a, d, pixels, q, depth, p)[0] for a, d in zip(alphas, depths)]
                by_height.append(dict(height_m=height, uv=q.tolist(), chart=measures))
            m0 = alphas[0]*(1-np.where(depths[1] <= depths[0], alphas[1], 0))
            # Compare the independently replayed body-only mask with the renderer's stored touch ROI.
            touch = f["a"].get("touch")
            roi_check = None
            if touch:
                u, v = np.rint(touch[:2]).astype(int)-[x0, y0]
                rad = max(6, round(f["scale"]*.127))
                roi_check = float(m0[v-rad:v+rad, u-rad:u+rad].sum()/(4*rad*rad))
            record = dict(frame=i, seconds=f["time"], ms_from_toi=1000*(f["time"]-event["t"]),
                          contact_world_xyz_m=(center+[origin[1], 0, origin[0]])[[2, 0, 1]].tolist(),
                          contact_pair_uv=project(p, points)[0].tolist(), chart_by_height=by_height,
                          old_logged_touch=touch, replayed_touch_body_only=roi_check,
                          old_logged_global_edge_px=f.get("edge"))
            gap, _, _ = solver.signed_contact(*rows[:, 1:7])
            record["rigid_hull_gap_m"] = float(gap)
            if number == 20:
                record["normal_force_n"] = float(structure[i*10, 6])
            if touch:
                record["touch_center_delta_uv_px"] = (np.array(touch[:2])-uv).tolist()
            results.append(record)
            crop = (frame[y0:y1, x0:x1].copy(), pixels, alphas, depths, p, uv, touch)
            snapshots.append(crop)
    finally:
        capture.release()
    draw_take_strip(dst / f"{name}.jpg", snapshots, results)
    exact = None
    if name != "p4-failure-r":
        fraction = event["t"]*FPS-(first-1)
        pre, post = [log["frames"][i] for i in (first-1, first)]
        # Express both camera matrices in the same absolute basis before interpolation.
        matrices = []
        for f in (pre, post):
            camera_matrix = np.array(f["camera"])
            camera_matrix[:, 3] -= camera_matrix[:, :3] @ [f["origin"][1], 0, f["origin"][0]]
            matrices.append(camera_matrix)
        p = (1-fraction)*matrices[0]+fraction*matrices[1]
        rows = recover_hit_pose(tracks, event)
        hulls = shape_at(rows, lower_shell_outline(solver), np.zeros(2))
        eye = -np.linalg.solve(p[:, :3], p[:, 3])
        exact = []
        for h in HEIGHTS:
            target = [event["y"], h, event["x"]]
            exact.append(dict(height_m=h, uv=project(p, target)[0].tolist(),
                              proxy_blocked_by=[key for key, hull in zip("ab", hulls)
                                                if clip_ray(eye, target, hull, .90)]))
    return dict(number=number, mode=log["mode"], view=view, source_az_deg=log["az"],
                sha256_movie=digest(movie), sha256_log=digest(log_path),
                source_movie=str(movie.relative_to(ROOT)), event=event,
                reference_event_only=(name == "p4-failure-r"),
                first_sampled_frame=first, exact_toi_camera_interpolated=exact, measurements=results)


def crosshair(image, xy, color, marker=cv.MARKER_CROSS):
    cv.drawMarker(image, tuple(np.rint(xy).astype(int)), color, marker, 13, 2, cv.LINE_AA)


def draw_take_strip(path, snapshots, records):
    panels = []
    for snapshot, record in zip(snapshots, records):
        crop, pixels, alphas, depths, p, uv, touch = snapshot
        origin_px = pixels[0, 0, :2]
        marked = crop.copy()
        for j, (a, d, color) in enumerate(zip(alphas, depths, COLORS)):
            other = 1-j
            mask = (a > ALPHA).astype(np.uint8)
            contour = mask & (1-cv.erode(mask, np.ones((3, 3), "uint8")))
            front = (alphas[other] < ALPHA) | (d <= depths[other])
            marked[(contour > 0) & front] = color
            hidden = (contour > 0) & ~front & ((pixels[..., 0]+pixels[..., 1]) % 6 < 2)
            marked[hidden] = color
        if touch:
            crosshair(marked, np.array(touch[:2])-origin_px, (73, 240, 95), cv.MARKER_TILTED_CROSS)
        crosshair(marked, uv-origin_px, (255, 255, 255))
        squared = np.concatenate((crop[76:277, 67:317], marked[76:277, 67:317]), axis=0)
        cv.putText(squared, f'F{record["frame"]}  {record["ms_from_toi"]:+.1f} ms',
                   (7, 24), cv.FONT_HERSHEY_SIMPLEX, .54, (255, 255, 255), 1, cv.LINE_AA)
        panels.append(squared)
    cv.imwrite(str(path), np.concatenate(panels, axis=1), [cv.IMWRITE_JPEG_QUALITY, 93])


def lower_shell_outline(solver):
    half_long, half_lat = solver.CORE
    edges = [(half_long, half_lat), (-half_long, half_lat),
             (-half_long, -half_lat), (half_long, -half_lat)]
    pts = []
    for i, (x, y) in enumerate(edges):
        angles = np.linspace(i*np.pi/2, (i+1)*np.pi/2, 33)
        pts.extend(np.column_stack((x+solver.AXLE_MIDPOINT+solver.CORNER_RADIUS*np.cos(angles),
                                    y+solver.CORNER_RADIUS*np.sin(angles))))
    return np.array(pts)


def clip_ray(eye, target, footprint, top):
    """First intersection with a rounded footprint extruded from .18 m to top."""
    next_vertex = np.roll(footprint, -1, axis=0)
    edge = next_vertex-footprint
    normal = np.column_stack((edge[:, 1], -edge[:, 0]))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    bounds = np.sum(normal*footprint, axis=1)
    norm3 = np.column_stack((normal[:, 1], np.zeros(len(normal)), normal[:, 0]))
    norm3 = np.vstack((norm3, [0, -1, 0], [0, 1, 0]))
    bounds = np.r_[bounds, -.18, top]
    delta = target-eye
    start = bounds-norm3@eye
    slope = norm3@delta
    keep = abs(slope) >= 1e-10
    if np.any(start[~keep] < -1e-6):
        return False
    cut = start[keep]/slope[keep]
    low = np.max(cut[slope[keep] < 0], initial=0.)
    high = np.min(cut[slope[keep] > 0], initial=1.)
    distance = np.linalg.norm(delta)
    return bool(low <= high+1e-7 and low < 1-RAY_TOLERANCE/distance)


def shape_at(rows, outline, origin):
    result = []
    for row in rows:
        c, s = math.cos(row[3]), math.sin(row[3])
        world = outline @ np.array([[c, s], [-s, c]])+row[1:3]-origin
        result.append(world)
    return result


def camera_search(inputs, log, tracks, structure, event, solver, dst):
    poses = []
    hit = event["t"]
    first = math.ceil(hit*FPS)
    exact = recover_hit_pose(tracks, event)
    outline = lower_shell_outline(solver)
    for f in (first-4, first-3, first-2, first-1, None, first, first+2, first+8):
        rows = exact if f is None else tracks[:, f*10]
        yaw = rows[:, 3]
        origin = (rows[:, 1:3]+solver.AXLE_MIDPOINT*np.column_stack((np.cos(yaw), np.sin(yaw)))).mean(0)
        points = np.array([world_position(row, event[f"contact_{key}_body_m"], origin,
                                          REFERENCE_HEIGHT) for row, key in zip(rows, "ab")])
        if f is None:
            cars = [{"X": row[1]+solver.AXLE_MIDPOINT*math.cos(row[3]),
                     "Y": row[2]+solver.AXLE_MIDPOINT*math.sin(row[3]),
                     "yaw": row[3], "pitch": row[12], "roll": row[13]} for row in rows]
        else:
            cars = [log["frames"][f][s] for s in "ab"]
        transforms = [renderer_transform(car, origin, row[14]) for car, row in zip(cars, rows)]
        poses.append(dict(frame=f, rows=rows, origin=origin, points=points, cars=cars,
                          transforms=transforms, hulls=shape_at(rows, outline, origin)))
    impact = next(pose for pose in poses if pose["frame"] is None)
    before = poses[1]

    def matrix_for(az, dist, height, focal):
        p = camera(az, dist, height, focal, .58, (640, 360))
        contact_uv = project(p, impact["points"].mean(0))[0]
        # Hold the principal-point offset in the moving mean-axle reference.
        p[:2] += (np.array([640, 360])-contact_uv)[:, None]*p[2]
        return p

    def ray_ok(p, pose, heights=HEIGHTS, top=.90):
        eye = -np.linalg.solve(p[:, :3], p[:, 3])
        return all(not clip_ray(eye, [point[0], h, point[2]], hull, top)
                   for point, hull in zip(pose["points"], pose["hulls"]) for h in heights)

    def room(p, pose):
        # Frame the full lower hull and conservative cabin roof box bound.
        boxes = np.array([[x, h, z, 1] for x in (-.96, .96)
                          for h in (0., 1.47) for z in (-2.36, 2.36)])
        uv = np.vstack([project(p, (boxes @ tr.T)[:, :3])[0] for tr in pose["transforms"]])
        return float(np.min(np.c_[uv, [W, H]-uv]))

    masks, cams, _ = inputs

    def chart_at(p, pose, view, step=1):
        center = pose["points"].mean(0)
        q, d = project(p, center)
        px, py = np.rint(q).astype(int)
        pixels = raster_pixels(px-124, py-100, px+125, py+101, step)
        f = pose["frame"]
        output = [chart_mask(p, transform, pixels, (masks[view], cams[view]),
                             view, car, j, 20, .98, structure[f*10] if f is not None else None)
                  for j, (car, transform) in enumerate(zip(pose["cars"], pose["transforms"]))]
        measures = [mask_metrics(alpha, depth, pixels, q, d, p)[0] for alpha, depth in output]
        return dict(contact_uv=q.tolist(), chart=measures), pixels, output

    # Refine near both common tangents of the planar collision hulls.
    tangent = math.degrees(impact["rows"][0, 3])
    azimuths = sorted(set(np.arange(0., 360., 5.)).union(
        float((tangent+offset+reverse) % 360)
        for offset in np.arange(-7., 7.01, .25) for reverse in (0, 180)))
    # Match the closest available source photograph on azimuth only.
    native = {2: 48., 3: 87., 4: 132.}
    count = 0
    valid_geometry = []
    valid_chart = []
    best = None
    chart_count = 0
    for dist in (13., 19., 27.):
        for height in (2., 3.2, 4.4, 5.8, 7.):
            for az in azimuths:
                p = matrix_for(az, dist, height, dist*126)
                margin = min(room(p, pose) for pose in (before, impact, poses[-1]))
                if margin < 24:
                    continue
                count += 1
                before_uv = project(p, before["points"])[0]
                opening = float(np.linalg.norm(before_uv[0]-before_uv[1]))
                physical_visible = ray_ok(p, impact) and ray_ok(p, before)
                proxy_pass = physical_visible and opening >= OPENING_MIN
                if proxy_pass:
                    valid_geometry.append((az, dist, height, p, margin, opening))
                source_delta = {v: abs((az-deg+180)%360-180) for v, deg in native.items()}
                view = min(source_delta, key=source_delta.get)
                if not physical_visible and source_delta[view] > 36.:
                    continue
                chart_count += 1
                reading, _, _ = chart_at(p, impact, view, step=1 if proxy_pass else 2)
                outline_gaps = [m["nearest_outline_px"] for m in reading["chart"]]
                if any(g is None for g in outline_gaps):
                    continue
                worst = max(map(abs, outline_gaps))
                blocked = any(m["is_in_front_of_world_point"] for m in reading["chart"])
                score = (not proxy_pass, blocked, worst, -margin)
                candidate = (score, az, dist, height, p, margin, opening, view)
                if best is None or candidate[0] < best[0]:
                    best = candidate
                if proxy_pass and not blocked and worst <= EDGE_TOLERANCE:
                    valid_chart.append(candidate)
    if not valid_geometry or best is None:
        raise RuntimeError("No camera satisfied the physical-only search; inspect the input geometry")
    _, az, dist, height, p, margin, opening, view = min(valid_chart, default=best, key=lambda c: c[0])
    readings = []
    for pose in poses:
        reading, pixels, output = chart_at(p, pose, view)
        points_uv, _ = project(p, pose["points"])
        reading.update(frame=pose["frame"], proxy_ray_clear=ray_ok(p, pose),
                       proxy_ray_clear_by_hull_top_m={str(h): ray_ok(p, pose, top=h) for h in (.8, .9, 1.)},
                       full_car_margin_px=room(p, pose), physical_patch_uv=points_uv.tolist(),
                       physical_patch_separation_px=float(np.linalg.norm(points_uv[0]-points_uv[1])))
        readings.append(reading)
    draw_proxy(dst / "camera-proxy.jpg", p, poses, readings)
    draw_camera_chart(dst / "camera-chart.jpg", p, poses, chart_at, view)
    hit_reading = readings[4]
    chart_pass = (hit_reading["proxy_ray_clear"]
                  and all(m["nearest_outline_px"] is not None
                          and abs(m["nearest_outline_px"]) <= EDGE_TOLERANCE
                          and not m["is_in_front_of_world_point"] for m in hit_reading["chart"]))
    return dict(az_deg=float(az), distance_m=dist, height_m=height, focal_px=dist*126,
                projection_matrix=p.tolist(), matrix_origin="per-frame mean of two axle midpoints",
                origin_at_toi_xy_m=impact["origin"].tolist(),
                camera_at_toi_world_xyz_m=(-np.linalg.solve(p[:, :3], p[:, 3])
                                           +[impact["origin"][1], 0, impact["origin"][0]])[[2, 0, 1]].tolist(),
                view=view, min_search_frame_margin_px=margin, opening_at_f205_px=opening,
                source_view_angle_delta_deg=float(abs((az-native[view]+180)%360-180)),
                framed_grid_candidates=count, proxy_pre_and_toi_pass_count=len(valid_geometry),
                probed_chart_candidates=chart_count,
                proxy_and_chart_pass_count=len(valid_chart),
                selected_camera_chart_fullres_pass=chart_pass, measurements=readings)


def draw_camera_chart(path, matrix, poses, chart_at, view):
    panels = []
    for pose in poses:
        if pose["frame"] not in (205, 207, None, 208, 210):
            continue
        record, pixels, layers = chart_at(matrix, pose, view)
        (alpha_a, za), (alpha_b, zb) = layers
        a = alpha_a*(1-alpha_b*(zb <= za))
        b = alpha_b*(1-alpha_a*(za < zb))
        panel = np.uint8((1-a-b)[..., None]*32 + a[..., None]*COLORS[0] + b[..., None]*COLORS[1])
        crosshair(panel, np.array(record["contact_uv"])-pixels[0, 0, :2], (255, 255, 255))
        text = "exact t0" if pose["frame"] is None else f'F{pose["frame"]}'
        cv.putText(panel, text, (9, 22), cv.FONT_HERSHEY_SIMPLEX, .56, (255, 255, 255), 1, cv.LINE_AA)
        panels.append(panel)
    cv.imwrite(str(path), np.concatenate(panels, axis=1), [cv.IMWRITE_JPEG_QUALITY, 93])


def draw_proxy(path, p, poses, readings):
    panels = []
    for pose, report in zip(poses, readings):
        if pose["frame"] not in (205, 207, None, 208, 210):
            continue
        # Pure geometry plate. Cross-sections at the assumed witness height, not textured cars.
        panel = np.full((287, 360, 3), (30, 30, 32), np.uint8)
        uv = np.array(report["contact_uv"])
        offset = uv-[180., 146.]
        for j, hull in enumerate(pose["hulls"]):
            xyz = np.column_stack((hull[:, 1], np.full(len(hull), REFERENCE_HEIGHT), hull[:, 0]))
            polygon = np.rint(project(p, xyz)[0]-offset).astype(np.int32)
            cv.fillConvexPoly(panel, polygon, tuple(round(ch*.30) for ch in COLORS[j]), cv.LINE_AA)
            cv.polylines(panel, [polygon], True, COLORS[j], 1, cv.LINE_AA)
        for point, color in zip(report["physical_patch_uv"], COLORS):
            crosshair(panel, np.array(point)-offset, color, cv.MARKER_TILTED_CROSS)
        crosshair(panel, uv-offset, (255, 255, 255))
        text = "exact t0" if pose["frame"] is None else f'F{pose["frame"]}'
        cv.putText(panel, text, (10, 25), cv.FONT_HERSHEY_SIMPLEX, .63, (255, 255, 255), 1, cv.LINE_AA)
        cv.putText(panel, f'patch delta {report["physical_patch_separation_px"]:.2f} px',
                   (10, 261), cv.FONT_HERSHEY_SIMPLEX, .53, (255, 255, 255), 1, cv.LINE_AA)
        panels.append(panel)
    cv.imwrite(str(path), np.concatenate(panels, axis=1), [cv.IMWRITE_JPEG_QUALITY, 93])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=ROOT / ".runtime/p6-rupture/input",
                     help="Prepared P5/P6 input folder with the checked source masks and cameras")
    cli.add_argument("--out", type=Path, default=ROOT / ".runtime/recheck/contact/replay")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv.setNumThreads(1)
    solver = runpy.run_path(str(P6 / "side/solve.py"))["p4"]
    inputs = read_chart_inputs(args.assets)
    search = P6 / "search"
    tracks = np.stack([np.loadtxt(search/f"20{k}.csv", delimiter=",", skiprows=1) for k in "ab"])
    structure = np.loadtxt(search/"20structure.csv", delimiter=",", skiprows=1)
    event = json.loads((search/"events.json").read_text())["20"][0]
    if tracks.shape != (2, 4801, 19) or structure.shape != (4801, 8) or not np.allclose(
        tracks[:, :, 0], np.arange(4801)/1200, rtol=0, atol=5.1e-10
    ):
        raise RuntimeError("20 data did not match the 1200 Hz physics clock")
    force_rows = np.flatnonzero(structure[:, 6] > 0)
    takes = {}
    for name, source in TAKES.items():
        takes[name] = evidence_for_take(name, source, inputs, tracks, structure, solver, args.out)
        print(f"{name}: F{takes[name]['first_sampled_frame']}", flush=True)
    source_log = json.loads(gzip.decompress((P6/"p6-5r/normal.json.gz").read_bytes()))
    camera_result = camera_search(inputs, source_log, tracks, structure, event, solver, args.out)
    summary = dict(software=dict(numpy=np.__version__, opencv=cv.__version__),
                   source_image_sha256=inputs[2],
                   physics_sha256={f.name: digest(f) for f in sorted(search.glob("20*.csv"))}
                                  | {"events.json": digest(search/"events.json")},
                   stage20_force_sample_times_s=structure[force_rows[[0, -1]], 0].tolist(),
                   stage20_gap_checks=[dict(frame=i, seconds=i/FPS,
                                            gap_m=solver.signed_contact(*tracks[:, i*10, 1:7])[0],
                                            force_n=structure[i*10, 6]) for i in range(203, 219)],
                   takes=takes, camera=camera_result)
    (args.out/"measurement.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(args.out/"measurement.json")


if __name__ == "__main__":
    main()
