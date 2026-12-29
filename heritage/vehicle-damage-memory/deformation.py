"""Rebar body-local deformation without the renderer or external mesh loader."""
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class Body:
    position: np.ndarray
    normal: np.ndarray
    part: np.ndarray
    part_names: tuple[str, ...]
    wheel_centres: dict[int, np.ndarray]


def _smoothstep(edge0: float, edge1: float, value: np.ndarray) -> np.ndarray:
    t = np.clip((value - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _roof_crush(position: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Continuous total roof travel through the four support measurements."""
    tx = np.clip((position[:, 0] + 0.62) / 1.24, 0.0, 1.0)
    ty = np.clip((position[:, 1] + 0.90) / 1.76, 0.0, 1.0)
    rear = support[0] * (1 - tx) + support[1] * tx
    front = support[2] * (1 - tx) + support[3] * tx
    travel_z = rear * (1 - ty) + front * ty
    vertical = _smoothstep(0.04, 0.68, position[:, 2])
    footprint = _smoothstep(-1.28, -0.88, position[:, 1])
    footprint *= 1.0 - _smoothstep(0.86, 1.28, position[:, 1])
    footprint *= _smoothstep(-0.93, -0.62, position[:, 0])
    footprint *= 1.0 - _smoothstep(0.62, 0.93, position[:, 0])
    return travel_z * vertical * footprint


def old_damage_mask(body: Body) -> np.ndarray:
    """Vertices whose persistent shape is governed only by ``state.door``."""
    ids = [
        i for i, name in enumerate(body.part_names)
        if name in {"door_FL_body", "door_RL_body"}
    ]
    y, z = body.position[:, 1], body.position[:, 2]
    panel = np.exp(-((y + 0.12) / 1.08) ** 4)
    panel *= np.exp(-((z - 0.05) / 0.52) ** 4)
    return np.isin(body.part, ids) & (body.position[:, 0] < -0.35) & (panel > 0.08)


def _deform_local(body: Body, state: np.record, travel: float, coupled=False) -> tuple[np.ndarray, np.ndarray]:
    position = body.position.copy()
    normal = body.normal.copy()

    # Rotate each real wheel assembly about its own mesh centre.  Wheel nodes
    # remain distinct from the body and are never included in panel crush.
    angle = -travel / 0.31
    cosine, sine = np.cos(angle), np.sin(angle)
    wheel_rotation = np.array(((1, 0, 0), (0, cosine, -sine), (0, sine, cosine)), dtype="f4")
    wheel_mask = np.zeros(len(position), dtype=bool)
    for part_id, centre in body.wheel_centres.items():
        selected = body.part == part_id
        wheel_mask |= selected
        position[selected] = (position[selected] - centre) @ wheel_rotation.T + centre
        normal[selected] = normal[selected] @ wheel_rotation.T

    # The left-door plastic variable is the sole driver of the old damage.
    # Once it freezes, the same input produces bit-identical local geometry.
    left = old_damage_mask(body)
    y, z = position[:, 1], position[:, 2]
    panel = np.exp(-((y + 0.12) / 1.08) ** 4) * np.exp(-((z - 0.05) / 0.52) ** 4)
    crease = 0.70 + 0.18 * np.cos((y + 0.05) * 8.1) + 0.12 * np.cos((z - 0.02) * 13.7)
    inward = float(state.door) * panel * np.clip(crease, 0.38, 1.0)
    if coupled:
        # Intrusion drives the inner card, B pillar and hardware. A continuous
        # taper through the jamb prevents the inner shell overtaking the skin.
        shared = {"body","interior","handle_FL","handle_RL","card_FL","card_RL",
                  "door_FL_body","door_RL_body","mirror_L","belt_FL","belt_RL",
                  "door_FL_glass_side_L","door_RL_glass_side_L","window_trim_L",
                  "glass_side_L","pillar_lining","belts_headrests","repeater_L"}
        zone = np.isin(body.part,[i for i,n in enumerate(body.part_names) if n in shared])
        depth = _smoothstep(.37,.80,-position[:,0])
        left = zone & (position[:,0] < -.37)
        falloff=1.-_smoothstep(.18,.50,z)
        inward *= depth*falloff
        # The cabin trim has a coarser tessellation; use a backing clearance
        # measured from the intrusion envelope, not the local crease peaks.
        backing=np.isin(body.part,[i for i,n in enumerate(body.part_names) if n in ("card_FL","card_RL","interior","belts_headrests","belt_FL","belt_RL")])
        inward[backing]=float(state.door)*1.15*depth[backing]*falloff[backing]

    position[left, 0] += inward[left]
    # Recompute a deterministic local normal approximation from the analytic
    # displacement gradient.  This retains the crease in all PBR passes.
    gy = inward * (-4.0 * ((y + 0.12) / 1.08) ** 3 / 1.08)
    gz = inward * (-4.0 * ((z - 0.05) / 0.52) ** 3 / 0.52)
    if coupled:
        gy-=float(state.door)*panel*1.458*np.sin((y+.05)*8.1)*depth*falloff
        gz-=float(state.door)*panel*1.644*np.sin((z-.02)*13.7)*depth*falloff
        gy*=normal[:,0]
        gz*=normal[:,0]
    normal[left, 1] -= gy[left]
    normal[left, 2] -= gz[left]

    # Bilinear interpolation of the four measured supports.  The d fields are
    # total support travel.  p is intentionally absent from this expression.
    support = np.maximum(
        np.array((state.d0, state.d1, state.d2, state.d3), dtype="f4"), 0.0
    )
    structure_names = {
        "body", "door_FL_glass_side_L", "door_FR_glass_side_R",
        "door_RL_glass_side_L", "door_RR_glass_side_R", "glass_rear",
        "glass_side_L", "glass_side_R", "glass_windshield", "headliner",
        "pillar_lining", "roof_fin", "window_trim_L", "window_trim_R",
    }
    structure_ids = np.array([i for i, name in enumerate(body.part_names) if name in structure_names], dtype="i4")
    structure = np.isin(body.part, structure_ids) & ~wheel_mask
    crush = _roof_crush(position, support)
    position[structure, 2] -= crush[structure]
    # Transform source normals by the deformation Jacobian.  Numerical
    # derivatives are evaluated only once per vertex and are deterministic.
    epsilon = 1e-3
    gradient = []
    for axis in range(3):
        displaced = position.copy()
        displaced[:, axis] += epsilon
        # Undo the just-applied vertical offset for evaluation in source space.
        displaced[:, 2] += crush
        gradient.append((_roof_crush(displaced, support) - crush) / epsilon)
    cx, cy, cz = gradient
    denominator = np.maximum(1.0 - cz, 0.15)
    original_z = normal[:, 2].copy()
    normal[structure, 0] += (cx * original_z / denominator)[structure]
    normal[structure, 1] += (cy * original_z / denominator)[structure]
    normal[structure, 2] = (original_z / denominator)[structure]
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    return position.astype("f4"), normal.astype("f4")


def _quaternion_matrix(state: np.record) -> np.ndarray:
    w, x, y, z = map(float, (state.qw, state.qx, state.qy, state.qz))
    scale = 2.0 / max(w * w + x * x + y * y + z * z, 1e-16)
    return np.array(
        (
            (1 - scale * (y * y + z * z), scale * (x * y - z * w), scale * (x * z + y * w)),
            (scale * (x * y + z * w), 1 - scale * (x * x + z * z), scale * (y * z - x * w)),
            (scale * (x * z - y * w), scale * (y * z + x * w), 1 - scale * (x * x + y * y)),
        ),
        dtype="f4",
    )


def deform_tick(
    body: Body,
    states: np.recarray,
    tick: int,
    *,
    damage: bool = True, coupled: bool = False,
) -> dict[str, Any]:
    """Return a world-space and body-local vertices for one 120 Hz tick."""
    if not 0 <= tick < len(states):
        raise IndexError(tick)
    state = states[tick]
    local, local_normal = (
        _deform_local(body, state, float(state.y - states[0].y), coupled)
        if damage
        else _deform_local(body, states[0], float(state.y - states[0].y))
    )
    rotation = _quaternion_matrix(state)
    translation = np.array((state.x, state.y, state.z), dtype="f4")
    return {
        "position": local @ rotation.T + translation,
        "position_local": local,
        "normal": local_normal @ rotation.T,
        "part": body.part,
        "part_names": body.part_names,
        "old_damage": old_damage_mask(body),
        "car_position": translation,
        "car_quaternion_wxyz": np.array((state.qw, state.qx, state.qy, state.qz), dtype="f4"),
        "door_m": float(state.door) if damage else 0.0,
        "roof_total_m": (
            np.array((state.d0, state.d1, state.d2, state.d3), dtype="f4")
            if damage
            else np.zeros(4, dtype="f4")
        ),
        "tick": int(tick),
    }


