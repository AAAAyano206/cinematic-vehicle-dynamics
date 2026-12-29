"""Replay synthetic anchors and perturb their hidden state for one step."""

from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RIG = ROOT / "extension" / "holdout" / "rig.py"
RUNNER = ROOT / "code" / "runner.cpp"
DURATION = 0.32
A = B = 1.0


@dataclass(frozen=True)
class Visible:
    q: float
    v: float
    peak: float = 0.0
    impulse: float = 0.0
    previous_force: float = 0.0

    def runner_input(self, step, count, excitation):
        return [
            1.0, self.q / 0.1, self.v * 0.1, A - 1.0, B - 1.0,
            excitation, step / count, self.peak / 0.1,
            self.impulse / 100.0, self.previous_force / 10000.0,
        ]


def load_rig():
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("memory_rig", RIG)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._RIGS


def close(actual, expected, tolerance=1e-10):
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=tolerance):
        raise AssertionError((actual, expected))


def advance(model, visible, memory, dt):
    mass, forces = model
    front, pull, memory_next = map(
        float, forces(visible.q, visible.v, memory, A, B, dt)
    )
    velocity = visible.v + dt / mass * (pull - front)
    return front, pull, velocity, memory_next


def update_from_visible(task, state, memory, dt):
    if task == "gamma":
        p = max(state.q, 0.0)
        return p + (memory - p) * math.exp(-dt * A / (0.014 * B))
    recruit = max(state.v, 0.0) / 0.024 if state.q > 0.0 else 0.0
    rate = recruit + 1.0 / 0.42
    target = recruit / rate
    return target + (memory - target) * math.exp(-dt * rate)


def history(task, model, excitation, hz):
    dt = 1.0 / hz
    state = Visible(0.0, 10.0 * excitation)
    memory = reconstructed = 0.0
    frames = [(state, memory)]
    max_error = 0.0
    for _ in range(round(DURATION * hz)):
        front, _, velocity, memory = advance(model, state, memory, dt)
        reconstructed = update_from_visible(task, state, reconstructed, dt)
        max_error = max(max_error, abs(memory - reconstructed))
        q = state.q + dt * velocity
        state = Visible(q, velocity, max(state.peak, q), state.impulse + dt * front, front)
        frames.append((state, memory))
    close(max_error, 0.0, 1e-12)
    return frames, max_error


def first_recontact(frames):
    separated = False
    for step in range(1, len(frames)):
        previous, current = frames[step - 1][0].q, frames[step][0].q
        separated |= previous > 0.0 and current <= 0.0
        if separated and previous <= 0.0 < current:
            return step
    raise AssertionError("synthetic gamma recontact missing")


def inspect_pair(task, name, model, frames, excitation, hz, step, factor):
    state, memory = frames[step]
    previous_state, _ = frames[step - 1]
    dt = 1.0 / hz
    alternative = memory * factor
    nominal = advance(model, state, memory, dt)
    intervention = advance(model, state, alternative, dt)
    front_diff, pull_diff, velocity_diff, _ = (
        changed - original for original, changed in zip(nominal, intervention)
    )

    # Independent closed forms apply to the positive-load anchors below.
    if task == "gamma":
        expected_front = 0.0
        if state.q > 0.0:
            assert nominal[0] > 0 and intervention[0] > 0
            expected_front = -66000.0 * A * (alternative - memory)
        expected_pull = 0.0
    else:
        assert 0 <= memory <= 1 and 0 <= alternative <= 1
        expected_front = 0.0
        opening = -math.expm1(min(state.q, 0.0) / 0.012)
        expected_pull = 16.0 * 64.0 * opening * (alternative - memory)
    close(front_diff, expected_front)
    close(pull_diff, expected_pull)
    close(velocity_diff, (expected_pull - expected_front) * dt / model[0], 1e-13)

    close(state.q - state.v * dt, previous_state.q, 1e-14)
    gamma_inferred = None
    delta_inferred = None
    if task == "gamma" and previous_state.q > 0.0 and state.previous_force > 0.0:
        previous_p = state.q - state.v * dt
        previous_memory = (138000.0 * previous_p - state.previous_force / A) / 66000.0
        gamma_inferred = update_from_visible(task, previous_state, previous_memory, dt)
        close(gamma_inferred, memory, 1e-13)
        assert not math.isclose(gamma_inferred, alternative, rel_tol=1e-10, abs_tol=1e-13)
    if task == "delta" and previous_state.q < 0.0:
        previous_opening = -math.expm1(previous_state.q / 0.012)
        previous_memory = (state.v - previous_state.v) / (64.0 * dt * previous_opening)
        delta_inferred = previous_memory * math.exp(-dt / 0.42)
        close(delta_inferred, memory, 1e-12)

    return dict(
        task=task, anchor=name, hz=hz, step=step, t_ms=step * dt * 1000,
        shared_runner_input=state.runner_input(step, round(DURATION * hz), excitation),
        previous_q=previous_state.q, gamma_memory_inferred_from_previous_force=gamma_inferred,
        delta_memory_inferred_with_previous_velocity=delta_inferred,
        memory=[memory, alternative], front_N=[nominal[0], intervention[0]],
        return_N=[nominal[1], intervention[1]], next_v_m_s=[nominal[2], intervention[2]],
        delta_front_N=front_diff, delta_return_N=pull_diff, delta_v_m_s=velocity_diff,
    )


def main():
    start = time.perf_counter()
    models = load_rig()
    cases = []
    reconstruction_error = {}
    for hz in (4800, 9600):
        gamma_contact, loaded_error = history("gamma", models["gamma"], 0.55, hz)
        gamma_return, return_error = history("gamma", models["gamma"], 0.25, hz)
        delta, delta_error = history("delta", models["delta"], 0.55, hz)
        reconstruction_error[hz] = [max(loaded_error, return_error), delta_error]
        recontact = first_recontact(gamma_return)
        anchors = [
            ("gamma", "loaded", gamma_contact, 0.55, round(0.015 * hz), 0.5),
            ("gamma", "opening-control", gamma_return, 0.25, round(0.060 * hz), 0.5),
            ("gamma", "recontact", gamma_return, 0.25, recontact, 2.0),
            ("delta", "contact-control", delta, 0.55, round(0.010 * hz), 0.5),
            ("delta", "opening", delta, 0.55, round(0.060 * hz), 0.5),
        ]
        for task, name, frames, excitation, step, factor in anchors:
            case = inspect_pair(task, name, models[task], frames, excitation, hz, step, factor)
            if name.endswith("control"):
                assert case["delta_front_N"] == case["delta_return_N"] == case["delta_v_m_s"] == 0.0
            else:
                assert case["delta_v_m_s"] != 0.0
            cases.append(case)
    print(json.dumps(dict(
        source_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (RIG, RUNNER)},
        reconstruction_error=reconstruction_error, cases=cases,
        elapsed_seconds=time.perf_counter() - start,
    ), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
