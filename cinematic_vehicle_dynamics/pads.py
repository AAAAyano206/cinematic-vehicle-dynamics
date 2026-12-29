"""Contact pad geometry and common-point wrench for the offset rear case."""

import numpy as np

from . import contact as motion

DRIVERS = (
    motion.Driver(
        13.50,
        0.92,
        24.0,
        0.14,
        steering=(
            (0.0, 0.0),
            (1.75, 0.0),
            (1.92, -1.707513),
            (2.23, -1.707513),
            (2.49, 0.0),
            (4.0, 0.0),
        ),
        pedal=(
            (0.0, 0.14, 0.0),
            (1.79, 0.14, 0.0),
            (2.09, 0.46, 0.0),
            (4.0, 0.46, 0.0),
        ),
    ),
    motion.Driver(
        0.0,
        0.0,
        29.30,
        0.16,
        steering=(
            (0.0, 0.0),
            (1.75, 0.0),
            (1.92, 0.526722),
            (2.23, 0.526722),
            (2.49, 0.0),
            (4.0, 0.0),
        ),
        pedal=(
            (0.0, 0.16, 0.0),
            (1.81, 0.16, 0.0),
            (2.03, 0.06, 0.04),
            (2.45, 0.06, 0.04),
            (2.75, 0.16, 0.0),
            (4.0, 0.16, 0.0),
        ),
    ),
)
PADS = np.array(
    ([-2.1319999935315366, -0.7100000000000001], [2.467999993531542, 0.20999999999999996])
)
NAMES = ("a_beam", "a_box", "a_rail", "b_beam", "b_box", "b_rail")
# SI units: elastic stiffness N/m, initial yield N, plastic hardening N/m.
ELASTIC = np.array([18.0, 15.0, 19.0, 15.0, 12.0, 17.0]) * 1e6
YIELD = np.array([45.0, 54.0, 75.0, 39.0, 46.0, 70.0]) * 1e3
HARDENING = np.array([2.30, 1.15, 2.15, 1.80, 0.90, 1.95]) * 1e6
COMPLIANCE = (1.0 / ELASTIC).sum()
FROZEN_STIFFNESS = 1.0 / COMPLIANCE
PAD_WINDOW_M = 0.10
FRICTION = 0.3
SHEAR_DAMPING = 34000.0
CONTACT_HEIGHT_ARM_M = 0.206
PITCH_INERTIA = 2150.0
ROLL_INERTIA = 645.0
EXPORT_HZ = 1200
DURATION = 4
PULSE_HEADER = (
    "time,closure,shortening,force,shear,slip,a_total,b_total,a_plastic,b_plastic,"
    + ",".join(name + "_plastic" for name in NAMES)
    + ",structure_force,plastic_work_j,pad_gap,elastic_energy_j"
)
PULSE_COLUMNS = {name: index for index, name in enumerate(PULSE_HEADER.split(","))}


def impulse_step(state, arm, impulse):
    """Apply P4's common-point linear and angular impulse before tire integration."""
    local = motion.rotate(-state[2], impulse)
    state[3:5] += local / motion.p3.MASS
    state[5] += motion.cross(arm, impulse) / motion.p3.YAW_INERTIA
    state[15] += local[0] * CONTACT_HEIGHT_ARM_M / PITCH_INERTIA
    state[17] += local[1] * CONTACT_HEIGHT_ARM_M / ROLL_INERTIA
