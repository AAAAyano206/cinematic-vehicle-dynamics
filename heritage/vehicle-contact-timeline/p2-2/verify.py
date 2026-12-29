"""Verify the delivered CSV against kinematic, dynamic, and convergence checks."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from solve import (
    AXLES, COLUMNS, END, OUTPUT, PITCH_INERTIA, RADIUS, RATE, SEAMS, SPRUNG_MASS,
    START, STATIC_COMPRESSION, STATIC_LOAD, SUSPENSION_C, SUSPENSION_K, TIRE_C,
    TIRE_K, UNSPRUNG_MASS, forcing, simulate,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def first_difference(values):
    return RATE / 12.0 * (
        values[:-4] - 8 * values[1:-3] + 8 * values[3:-1] - values[4:]
    )


def second_difference(values):
    return RATE**2 / 12.0 * (
        -values[:-4] + 16 * values[1:-3] - 30 * values[2:-2]
        + 16 * values[3:-1] - values[4:]
    )


def verify(path):
    with path.open(newline="") as file:
        require(tuple(next(csv.reader(file))) == COLUMNS, "Unexpected CSV header")
        data = np.loadtxt(file, delimiter=",", ndmin=2)
    ticks = np.arange(round(START * RATE), round(END * RATE) + 1)
    require(data.shape == (ticks.size, len(COLUMNS)), "Unexpected CSV dimensions")
    require(np.isfinite(data).all(), "Non-finite output")
    time, distance, speed = data[:, :3].T
    phases, body, pitch = data[:, 3:5], data[:, 5], data[:, 6]
    wheel, road, load = data[:, 7:9], data[:, 9:11], data[:, 11:13]
    cut_start = -ticks[0]
    cut_end = cut_start + 4 * RATE
    cut = slice(cut_start, cut_end + 1)
    require(np.array_equal(time, np.round(ticks / RATE, 12)), "Incorrect time grid")
    require(distance[cut_start] == 0.0, "Nonzero distance at t=0")
    require(np.array_equal(speed[[cut_start, cut_end]], [8.5, 14.5]),
            "Unexpected cut speed endpoints")
    require(np.all(np.diff(speed) >= 0.0), "Velocity decreases")
    require(np.all(np.diff(distance) > 0.0), "Travel reverses")
    require(np.all(phases[0] == 0.0) and np.all(np.diff(phases, axis=0) > 0.0),
            "Wheel phase is not cumulative")
    slip = np.max(np.abs(RADIUS * (phases - phases[cut_start]) - distance[:, None]))
    speed_error = np.max(np.abs(first_difference(distance) - speed[2:-2]))
    require(slip < 2e-12, "Rolling phase is inconsistent with travel")
    require(speed_error < 1e-6, "Travel derivative is inconsistent with velocity")

    middle = slice(2, -2)
    _, road_speed, pitch_moment = forcing(time[middle])
    suspension_stroke = body[:, None] + pitch[:, None] * AXLES - wheel
    spring_force = (
        -SUSPENSION_K * suspension_stroke[middle]
        - SUSPENSION_C * first_difference(suspension_stroke)
    )
    deflection = STATIC_COMPRESSION + road - wheel
    load_error = np.max(np.abs(
        TIRE_K * deflection[middle] + TIRE_C * (road_speed - first_difference(wheel))
        - load[middle]
    ))
    heave_error = np.max(np.abs(
        SPRUNG_MASS * second_difference(body) - spring_force.sum(axis=1)
    ))
    pitch_error = np.max(np.abs(
        PITCH_INERTIA * second_difference(pitch) - spring_force @ AXLES - pitch_moment
    ))
    wheel_error = np.max(np.abs(
        UNSPRUNG_MASS * second_difference(wheel)
        - (load[middle] - STATIC_LOAD - spring_force)
    ))
    require(max(load_error, heave_error, pitch_error, wheel_error) < 0.1,
            "CSV finite-difference equation residual exceeded 0.1 N or N·m")
    require(np.all(load > 0.0) and np.all((deflection > 0.0) & (deflection < RADIUS)),
            "Wheel loses contact or tire compression is invalid")
    require(np.max(np.abs(body)) < 0.012 and np.max(np.abs(wheel)) < 0.012,
            "Displacement exceeded the tracking shot limits")
    require(np.max(np.abs(pitch)) < np.radians(0.5), "Pitch exceeded 0.5 degrees")

    refined = simulate(2 * RATE)[::2]
    displacement_delta = np.max(np.abs(data[:, [5, 7, 8]] - refined[:, [5, 7, 8]]))
    pitch_delta = np.max(np.abs(pitch - refined[:, 6]))
    load_delta = np.max(np.abs(load - refined[:, 11:13]))
    require(displacement_delta < 1e-5 and pitch_delta < 1e-5 and load_delta < 0.5,
            "Doubling the integration rate changed the solution beyond tolerance")

    acceleration = first_difference(speed)
    seam_positions = SEAMS[:, 0, None] - AXLES
    seam_times = np.interp(seam_positions, distance, time)
    print(f"PASS · {len(data)} rows at {RATE} Hz · {time[0]:g} to {time[-1]:g} s")
    print(f"SHA-256 {hashlib.sha256(path.read_bytes()).hexdigest()}")
    print(f"Cut travel {distance[cut_end]:.6f} m · peak acceleration {acceleration.max():.6f} m/s²")
    print(f"Cut wheel turns {distance[cut_end] / RADIUS / (2 * np.pi):.6f}")
    print(f"Rolling position residual {slip:.3g} m · travel derivative residual {speed_error:.3g} m/s")
    print(f"Equation residuals: load {load_error:.3g} N, heave {heave_error:.3g} N, "
          f"pitch {pitch_error:.3g} N·m, unsprung {wheel_error:.3g} N")
    print(f"1200 vs 2400 Hz: {displacement_delta:.3g} m, {pitch_delta:.3g} rad, {load_delta:.3g} N")
    print(f"Cut body {body[cut].min()*1000:+.3f} to {body[cut].max()*1000:+.3f} mm")
    print(f"Cut pitch {np.degrees(pitch[cut].min()):+.3f} to {np.degrees(pitch[cut].max()):+.3f} deg")
    for index, axle in enumerate(("front", "rear")):
        print(f"{axle} cut: wheel {wheel[cut, index].min()*1000:+.3f} to "
              f"{wheel[cut, index].max()*1000:+.3f} mm, "
              f"road {road[cut, index].min()*1000:+.3f} to "
              f"{road[cut, index].max()*1000:+.3f} mm, "
              f"load {load[cut, index].min():.2f} to {load[cut, index].max():.2f} N, "
              f"compression {deflection[cut, index].min()*1000:.3f} to "
              f"{deflection[cut, index].max()*1000:.3f} mm")
    print("Seam times (front / rear seconds):")
    for front_time, rear_time in seam_times:
        print(f"  {front_time:.3f} / {rear_time:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=OUTPUT)
    args = parser.parse_args()
    verify(args.path)


if __name__ == "__main__":
    main()
