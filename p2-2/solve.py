"""Generate the R115 03 half-car motion trace with NumPy."""

import argparse
from pathlib import Path

import numpy as np


RATE = 1200
START = -0.1
END = 4.1
WARM_START = -2.1
DURATION = 4.0
INITIAL_SPEED = 8.5
SPEED_GAIN = 6.0
RADIUS = 0.330
WHEELBASE = 2.8
FRONT_OFFSET = 1.38
AXLES = np.array([FRONT_OFFSET, FRONT_OFFSET - WHEELBASE])

# One lateral half of a straight-running four-wheel vehicle.
GRAVITY = 9.81
SPRUNG_MASS = 760.0
UNSPRUNG_MASS = np.array([40.0, 43.0])
PITCH_INERTIA = 1120.0
CG_HEIGHT = 0.50
SUSPENSION_K = np.array([37_000.0, 41_000.0])
SUSPENSION_C = np.array([2750.0, 2900.0])
TIRE_K = np.array([228_000.0, 242_000.0])
TIRE_C = np.array([125.0, 135.0])
SPRUNG_WEIGHT_SPLIT = np.array([-AXLES[1], AXLES[0]]) / WHEELBASE
STATIC_LOAD = GRAVITY * (SPRUNG_MASS * SPRUNG_WEIGHT_SPLIT + UNSPRUNG_MASS)
STATIC_COMPRESSION = STATIC_LOAD / TIRE_K

# Each row is a shared road seam (station, depth, Gaussian width), in metres.
SEAMS = np.array([
    [5.8, 0.0022, 0.082],
    [14.9, 0.0029, 0.090],
    [25.7, 0.0025, 0.077],
    [37.0, 0.0032, 0.101],
    [44.8, 0.0021, 0.080],
])
COLUMNS = ("t", "s", "v", "front", "rear", "body", "pitch", "zf", "zr",
           "roadf", "roadr", "loadf", "loadr")
OUTPUT = Path(__file__).with_name("trace.csv")


def longitudinal(time):
    """Analytic distance, velocity, and acceleration in travel coordinates."""
    progress = np.clip(time / DURATION, 0.0, 1.0)
    speed = INITIAL_SPEED + SPEED_GAIN * progress**2 * (3.0 - 2.0 * progress)
    acceleration = 6.0 * SPEED_GAIN / DURATION * progress * (1.0 - progress)
    distance = (INITIAL_SPEED * time
                + SPEED_GAIN * DURATION * progress**3 * (1.0 - 0.5 * progress)
                + SPEED_GAIN * np.maximum(time - DURATION, 0.0))
    return distance, speed, acceleration


def road_profile(station):
    """Evaluate the synthetic apron height and its spatial derivative."""
    amplitude = np.array([0.0016, 0.00075, 0.00032])
    wave_number = 2.0 * np.pi / np.array([10.8, 3.7, 1.29])
    phase = station[..., None] * wave_number + np.array([0.6, -0.7, 1.2])
    height = np.sum(amplitude * np.sin(phase), axis=-1)
    slope = np.sum(amplitude * wave_number * np.cos(phase), axis=-1)

    seam_station, depth, width = SEAMS.T
    offset = (station[..., None] - seam_station) / width
    seam_height = -depth * np.exp(-0.5 * offset**2)
    height += np.sum(seam_height, axis=-1)
    slope -= np.sum(seam_height * offset / width, axis=-1)
    return height, slope


def forcing(time):
    distance, speed, acceleration = longitudinal(time)
    road, slope = road_profile(distance[..., None] + AXLES)
    pitch_moment = (SPRUNG_MASS + UNSPRUNG_MASS.sum()) * CG_HEIGHT * acceleration
    return road, slope * speed[..., None], pitch_moment


def tire_load(wheel_z, wheel_speed, road, road_speed):
    load = STATIC_LOAD + TIRE_K * (road - wheel_z) + TIRE_C * (road_speed - wheel_speed)
    return np.maximum(0.0, load)


def derivative(state, road, road_speed, pitch_moment):
    # State is four displacements followed by their four time derivatives.
    body, pitch = state[:2]
    body_speed, pitch_speed = state[4:6]
    wheel_z, wheel_speed = state[2:4], state[6:8]
    suspension_travel = body + AXLES * pitch - wheel_z
    suspension_speed = body_speed + AXLES * pitch_speed - wheel_speed
    suspension_force = -SUSPENSION_K * suspension_travel - SUSPENSION_C * suspension_speed
    load = tire_load(wheel_z, wheel_speed, road, road_speed)

    rate = np.empty_like(state)
    rate[:4] = state[4:]
    rate[4] = (suspension_force[0] + suspension_force[1]) / SPRUNG_MASS
    rate[5] = (AXLES @ suspension_force + pitch_moment) / PITCH_INERTIA
    rate[6:8] = (load - STATIC_LOAD - suspension_force) / UNSPRUNG_MASS
    return rate


def simulate(rate=RATE):
    first_tick, output_tick, last_tick = (
        round(WARM_START * rate), round(START * rate), round(END * rate)
    )
    times = np.arange(first_tick, last_tick + 1) / rate
    stage_times = np.arange(2 * first_tick, 2 * last_tick + 1) / (2 * rate)
    road, road_speed, pitch_moment = forcing(stage_times)
    states = np.zeros((len(times), 8))
    step = 1.0 / rate

    for index, state in enumerate(states[:-1]):
        start = 2 * index
        midpoint = start + 1
        end = start + 2
        k1 = derivative(state, road[start], road_speed[start], pitch_moment[start])
        k2 = derivative(state + 0.5 * step * k1, road[midpoint],
                        road_speed[midpoint], pitch_moment[midpoint])
        k3 = derivative(state + 0.5 * step * k2, road[midpoint],
                        road_speed[midpoint], pitch_moment[midpoint])
        k4 = derivative(state + step * k3, road[end], road_speed[end], pitch_moment[end])
        states[index + 1] = state + step / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    first = output_tick - first_tick
    times = times[first:]
    states = states[first:]
    road = road[2 * first::2]
    road_speed = road_speed[2 * first::2]
    loads = tire_load(states[:, 2:4], states[:, 6:8], road, road_speed)
    distance, speed, _ = longitudinal(times)
    phase = (distance - distance[0]) / RADIUS
    return np.column_stack((times, distance, speed, phase, phase, states[:, :4], road, loads))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    trace = simulate()
    np.savetxt(args.output, trace, fmt="%.12f", delimiter=",",
               header=",".join(COLUMNS), comments="")
    print(f"Wrote {len(trace)} rows at {RATE} Hz to {args.output.name}")


if __name__ == "__main__":
    main()
