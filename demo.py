"""Plot and check example trajectories."""

from __future__ import annotations

from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.signal import lfilter

from trajectory_generator import MultiTrajectory, Trajectory


FloatArray = NDArray[np.float64]
DT = 0.001
TRIM = 20


class SingleSample(TypedDict):
    targets: list[float]
    positions: FloatArray
    time: FloatArray
    velocity: FloatArray
    acceleration: FloatArray
    jerk: FloatArray
    limits: FloatArray


class MultiSample(TypedDict):
    targets: list[list[float]]
    positions: FloatArray
    time: FloatArray
    velocity: FloatArray
    acceleration: FloatArray
    jerk: FloatArray
    limits: FloatArray


def backward_differences(values: FloatArray, dt: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    velocity = lfilter(np.array([25, -48, 36, -16, 3], dtype=float) / (12.0 * dt), [1.0], values)
    acceleration = lfilter(np.array([35, -104, 114, -56, 11], dtype=float) / (12.0 * dt**2), [1.0], values)
    jerk = lfilter(np.array([5, -18, 24, -14, 3], dtype=float) / (2.0 * dt**3), [1.0], values)
    return velocity.astype(float), acceleration.astype(float), jerk.astype(float)


def sample_single_axis() -> SingleSample:
    motion = Trajectory(
        start=2.0,
        velocity=100.0,
        acceleration=500.0,
        jerk=1000.0,
        bounds=(0.0, 100.0),
    )

    targets = [100.0, 10.0, 60.0]
    for target in targets:
        motion.move_to(target)

    positions: list[float] = []
    while not motion.done:
        positions.append(motion.step(DT))

    position_array = np.asarray(positions, dtype=float)
    time = np.arange(len(position_array), dtype=float) * DT
    velocity, acceleration, jerk = backward_differences(position_array, DT)

    return {
        "targets": targets,
        "positions": position_array[TRIM:],
        "time": time[TRIM:],
        "velocity": velocity[TRIM:],
        "acceleration": acceleration[TRIM:],
        "jerk": jerk[TRIM:],
        "limits": motion.limits,
    }


def sample_multi_axis() -> MultiSample:
    motion = MultiTrajectory(
        start=[20.0, 50.0, 10.0],
        velocity=[50.0, 30.0, 80.0],
        acceleration=[200.0, 120.0, 300.0],
        jerk=[1000.0, 800.0, 1500.0],
        bounds=([0.0, 0.0, 0.0], [100.0, 100.0, 100.0]),
    )

    targets = [
        [80.0, 20.0, 90.0],
        [10.0, 90.0, 40.0],
        [60.0, 40.0, 70.0],
    ]
    for target in targets:
        motion.move_to(target)

    samples: list[FloatArray] = []
    while not motion.done:
        samples.append(motion.step(DT))

    positions = np.asarray(samples, dtype=float)
    time = np.arange(len(positions), dtype=float) * DT

    derivatives = [backward_differences(positions[:, axis], DT) for axis in range(positions.shape[1])]
    velocity = np.column_stack([item[0] for item in derivatives])
    acceleration = np.column_stack([item[1] for item in derivatives])
    jerk = np.column_stack([item[2] for item in derivatives])

    return {
        "targets": targets,
        "positions": positions[TRIM:],
        "time": time[TRIM:],
        "velocity": velocity[TRIM:],
        "acceleration": acceleration[TRIM:],
        "jerk": jerk[TRIM:],
        "limits": motion.limits,
    }


def check_limits(values: FloatArray, limit: float, label: str) -> bool:
    observed = float(np.max(np.abs(values)))
    passed = observed <= float(limit) * 1.05
    print(f"{label}: observed={observed:.6f}, limit={float(limit):.6f}, pass={passed}")
    return passed


def plot_single_axis(data: SingleSample) -> None:
    figure, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

    axes[0].plot(data["time"], data["positions"], color="tab:blue")
    axes[0].set_ylabel("position")
    axes[0].set_title("Single-axis trajectory")

    axes[1].plot(data["time"], data["velocity"], color="tab:orange")
    axes[1].axhline(data["limits"][0], linestyle="--", color="tab:red")
    axes[1].axhline(-data["limits"][0], linestyle="--", color="tab:red")
    axes[1].set_ylabel("velocity")

    axes[2].plot(data["time"], data["acceleration"], color="tab:green")
    axes[2].axhline(data["limits"][1], linestyle="--", color="tab:red")
    axes[2].axhline(-data["limits"][1], linestyle="--", color="tab:red")
    axes[2].set_ylabel("acceleration")

    axes[3].plot(data["time"], data["jerk"], color="tab:purple")
    axes[3].axhline(data["limits"][2], linestyle="--", color="tab:red")
    axes[3].axhline(-data["limits"][2], linestyle="--", color="tab:red")
    axes[3].set_ylabel("jerk")
    axes[3].set_xlabel("time [s]")

    for axis in axes:
        axis.grid(True)
    figure.tight_layout()


def plot_multi_axis(data: MultiSample) -> None:
    figure, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    colors = ["tab:blue", "tab:orange", "tab:green"]

    for axis_index in range(data["positions"].shape[1]):
        color = colors[axis_index % len(colors)]
        axes[0].plot(data["time"], data["positions"][:, axis_index], color=color, label=f"axis {axis_index}")
        axes[1].plot(data["time"], data["velocity"][:, axis_index], color=color, label=f"axis {axis_index}")
        axes[2].plot(data["time"], data["acceleration"][:, axis_index], color=color, label=f"axis {axis_index}")
        axes[3].plot(data["time"], data["jerk"][:, axis_index], color=color, label=f"axis {axis_index}")

        axes[1].axhline(data["limits"][axis_index, 0], linestyle="--", color=color, alpha=0.5)
        axes[1].axhline(-data["limits"][axis_index, 0], linestyle="--", color=color, alpha=0.5)
        axes[2].axhline(data["limits"][axis_index, 1], linestyle="--", color=color, alpha=0.5)
        axes[2].axhline(-data["limits"][axis_index, 1], linestyle="--", color=color, alpha=0.5)
        axes[3].axhline(data["limits"][axis_index, 2], linestyle="--", color=color, alpha=0.5)
        axes[3].axhline(-data["limits"][axis_index, 2], linestyle="--", color=color, alpha=0.5)

    labels = ["position", "velocity", "acceleration", "jerk"]
    for axis, label in zip(axes, labels, strict=True):
        axis.set_ylabel(label)
        axis.grid(True)
        axis.legend()
    axes[0].set_title("Multi-axis trajectory")
    axes[3].set_xlabel("time [s]")
    figure.tight_layout()


def main() -> None:
    single = sample_single_axis()
    multi = sample_multi_axis()

    print("Single-axis checks:")
    check_limits(single["velocity"], float(single["limits"][0]), "velocity")
    check_limits(single["acceleration"], float(single["limits"][1]), "acceleration")
    check_limits(single["jerk"], float(single["limits"][2]), "jerk")
    print(f"Single-axis final position: {single['positions'][-1]:.6f}")

    print("\nMulti-axis checks:")
    for axis in range(multi["limits"].shape[0]):
        check_limits(multi["velocity"][:, axis], float(multi["limits"][axis, 0]), f"axis {axis} velocity")
        check_limits(multi["acceleration"][:, axis], float(multi["limits"][axis, 1]), f"axis {axis} acceleration")
        check_limits(multi["jerk"][:, axis], float(multi["limits"][axis, 2]), f"axis {axis} jerk")
    print(f"Multi-axis final position: {multi['positions'][-1]}")

    plot_single_axis(single)
    plot_multi_axis(multi)
    if "agg" in plt.get_backend().lower():
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
