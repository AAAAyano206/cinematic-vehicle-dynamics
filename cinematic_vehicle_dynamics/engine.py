"""One clock for lateral impact, trip and roof slide. The only inputs are parameters."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import impact
from . import rollover as roll
from .chassis import HEADER
from .contact import Driver

DAMAGE = (
    "t,door,front,pillar,sill,permanent,force,work,roof,load,slip,trip,"
    "roof_rl,roof_rr,roof_fl,roof_fr,load_rl,load_rr,load_fl,load_fr"
)


@dataclass(frozen=True)
class Config:
    substeps: int = 4
    curb: bool = True
    roof_mu: float = 0.20
    roof_yield_n: float = 27500.0
    roof_damping: float = 15000.0
    elastic_feedback: bool = False
    steering_gain: float = 0.38726
    tread_scale: float = 0.0
    patch: bool = False
    series: bool = False
    edge: bool = False
    split: bool = False
    coupled: bool = False
    mount_speed: float = 0.
    curb_angle: float = roll.Curb.angle
    curb_offset: float = 0.
    block_mass_kg: float = 0.
    mount_yield_n: float = 0.

    def __post_init__(self):
        if type(self.substeps) is not int or self.substeps not in (4, 8, 16, 32):
            raise ValueError("substeps must be 4, 8, 16 or 32")
        if not all(type(x) is bool for x in (self.curb, self.elastic_feedback, self.patch, self.series, self.edge, self.split, self.coupled)):
            raise ValueError("curb and elastic_feedback must be boolean")
        if self.block_mass_kg and (not self.edge or not self.curb or not 300 <= self.block_mass_kg <= 20000):
            raise ValueError("mobile curb requires an edge tire and a positive effective mass")
        if self.coupled and not self.mount_speed:
            raise ValueError("coupled contact needs a speed bound")
        if self.mount_speed and (not self.split or not 1 <= self.mount_speed <= 30):
            raise ValueError("mount_speed requires the split model and a finite bound")
        if self.split and (self.edge or not self.series):
            raise ValueError("split and edge are separate series models")
        if self.edge and not self.series:
            raise ValueError("edge requires series")
        if self.series and (not self.patch or not 0 < self.tread_scale < 1.55 or self.mount_yield_n):
            raise ValueError("series requires a finite patch, 0 < tread_scale < 1.55 and no parallel yield")
        for field, lo, hi in [
            ("roof_mu", 0, 1),
            ("roof_yield_n", 1, 1e9),
            ("roof_damping", 0, 40000),
            ("curb_offset", -2., 2.),
            ("curb_angle", 0, 1.55),
            ("steering_gain", 0, 0.5),
            ("tread_scale", 0, 10),
            ("mount_yield_n", 0, 1e7),
        ]:
            value = getattr(self, field)
            if not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"{field} must be in [{lo}, {hi}]")


@dataclass
class Result:
    config: Config
    a: np.ndarray
    b: np.ndarray
    damage: np.ndarray
    metrics: dict
    impacts: list
    mounts: np.ndarray | None = None
    block: np.ndarray | None = None

    def save(self, output):
        path = Path(output)
        path.mkdir(exist_ok=True, parents=True)
        for key, values, header in (
            ("a", self.a, HEADER),
            ("b", self.b, HEADER),
            ("damage", self.damage, DAMAGE),
        ):
            np.savetxt(
                path / (key + ".csv"), values, header=header, delimiter=",", comments="", fmt="%.9f"
            )
        summary = dict(config=asdict(self.config), metrics=self.metrics, impacts=self.impacts)
        (path / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def simulate(config=Config()):
    drivers = (
        Driver(
            3.34,
            -3.45,
            24.0,
            0.135,
            lanes=((0.60, 1.82, -1.95 + config.steering_gain), (1.82, 3.12, -3.85)),
        ),
        Driver(0.0, 0.0, 24.05, 0.135, lanes=((1.55, 2.50, 0.70),)),
    )
    tracks, _, structure, events, *_ = impact.simulate(
        drivers, config.elastic_feedback, roll.RATE, 5
    )
    start = round(roll.SHIFT * roll.RATE)
    end = start + 4 * roll.RATE + 1

    # Preserve the historical P6/P7 nine-decimal interchange precision.
    def clip(array):
        values = np.array([[float(f"{v:.9f}") for v in row] for row in array[start:end]])
        values[:, 0] = np.arange(len(values)) / roll.RATE
        return values

    source = dict(a=clip(tracks[0]), structure=clip(structure))
    b = clip(tracks[1])
    for event in events:
        event["t"] -= roll.SHIFT
    handoff = round(roll.HANDOFF * roll.RATE)
    if np.any(source["structure"][handoff:, 6] > 0):
        raise ValueError("Pair is still in contact or collides again after handoff")
    case = roll.Case(roll.Curb(angle=config.curb_angle, y=roll.Curb.y+config.curb_offset) if config.curb else None, config.roof_yield_n, config.roof_mu)
    block = np.zeros((len(b),3)) if config.block_mass_kg else None
    mounts = np.zeros((len(b),4,3)) if config.mount_yield_n or config.series else None
    a, d, ledger = roll.integrate(
        source, case, substeps=config.substeps, roof_damping=config.roof_damping,
        tread_scale=config.tread_scale, patch=config.patch,
        coupled=config.coupled, mount_speed=config.mount_speed, block=block, block_mass=config.block_mass_kg,
        yield_n=config.mount_yield_n, mounts=mounts, series="split" if config.split else "edge" if config.edge else config.series,
    )
    # Refine the corner names from positions, in the body frame (+Y is left).
    # Solver order is RR, RL, FR, FL. Expose RL, RR, FL, FR for both channels.
    d[:, 12:20] = d[:, [13, 12, 15, 14, 17, 16, 19, 18]]
    metrics = roll.summarize(a, d, ledger)
    margin = roll.projection_clearance(a[handoff:], b[handoff:]).min()
    metrics.update(
        minimum_component_margin_m=float(margin),
        handoff_s=roll.HANDOFF,
        qualified_clearance=bool(margin > 0),
        rate_hz=roll.RATE,
        roll_hz=config.substeps * roll.RATE,
    )
    if not all(np.isfinite(x).all() for x in (a, b, d)):
        raise ArithmeticError("non-finite state")
    return Result(config, a, b, d, metrics, events, mounts, block)
