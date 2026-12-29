"""Birth and persistence of Rebar's contact-driven world-space particles."""
from pathlib import Path

import numpy as np


STATE_HZ = 120
PARTICLE_COLUMNS = "tick,pillar,force,x,y,z,vx,vy,vz,lifetime,power"


def load_history(data: Path) -> tuple[np.recarray, np.recarray]:
    states = np.genfromtxt(data / "states.csv.gz", delimiter=",", names=True).view(np.recarray)
    contacts = np.genfromtxt(data / "contacts.csv.gz", delimiter=",", names=True)
    ticks = np.arange(480)
    if not np.array_equal(states.tick, ticks):
        raise ValueError("expected 480 sequential 120 Hz state ticks")
    contacts = contacts.reshape(len(states), 4).view(np.recarray)
    if not (np.all(contacts.tick == ticks[:, None]) and np.all(contacts.id == np.arange(4))):
        raise ValueError("contact rows must be ordered by tick and pillar")
    return states, contacts


def sparks(states: np.recarray, contacts: np.recarray, seed: int = 941) -> np.ndarray:
    """Emit only from a currently loaded roof contact, using the archived RNG."""
    if contacts.shape != (len(states), 4):
        raise ValueError("expected four support records per state")
    rng = np.random.default_rng(seed)
    rows = []
    for tick, state in enumerate(states):
        for pillar, contact in enumerate(contacts[tick]):
            if contact.force <= 500 or state.vy <= 0:
                continue
            speed = state.vy
            count = rng.poisson(.75 * (speed / 12.) ** 1.1
                                * (1 - np.exp(-contact.force / 6000)) * 6.)
            for _ in range(count):
                lifetime = rng.uniform(.04, .22)
                rows.append((
                    tick, pillar, contact.force, contact.x, contact.y, max(.005, contact.z),
                    rng.normal(0, 1.1), speed * rng.uniform(.11, .77),
                    rng.uniform(.15, 1.48), lifetime, rng.uniform(.2, 1.),
                ))
    return np.array(rows, dtype=float).reshape(-1, len(PARTICLE_COLUMNS.split(",")))


def trails(tick: float, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return head, short trailing point and intensity for living particles."""
    age = (tick - rows[:, 0]) / STATE_HZ
    alive = (age >= 0) & (age < rows[:, 9])
    particles = rows[alive]
    age = age[alive, None]

    def position(dt):
        world = particles[:, 3:6] + particles[:, 6:9] * dt
        world[:, 2] = np.maximum(.002, world[:, 2] - 4.905 * dt.ravel() ** 2)
        return world

    return (position(age), position(np.maximum(age - .008, 0)),
            particles[:, 10] * (1 - age.ravel() / particles[:, 9]) ** 2)
