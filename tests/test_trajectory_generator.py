from pathlib import Path
import unittest

import matplotlib
import numpy as np
from scipy.signal import lfilter

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from trajectory_generator import MultiAxisTrajectoryGenerator
from trajectory_generator import SingleAxisTrajectoryGenerator


DT = 0.001
TRIM = 20
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"


def backward_differences(values, dt):
    velocity = lfilter(np.array([25, -48, 36, -16, 3], dtype=float) / (12.0 * dt), [1.0], values)
    acceleration = lfilter(np.array([35, -104, 114, -56, 11], dtype=float) / (12.0 * dt**2), [1.0], values)
    jerk = lfilter(np.array([5, -18, 24, -14, 3], dtype=float) / (2.0 * dt**3), [1.0], values)
    return velocity, acceleration, jerk


def sample_single_axis_trajectory():
    trajectory = SingleAxisTrajectoryGenerator(
        pos_min=0.0,
        pos_max=100.0,
        init_pos=2.0,
        limits=[100.0, 500.0, 1000.0],
    )

    targets = [100.0, 10.0, 60.0]
    for target in targets:
        trajectory.update_target(target)

    samples = []
    for _ in range(50000):
        samples.append(trajectory.get_position(DT))
        if not trajectory.is_busy():
            break

    positions = np.asarray(samples, dtype=float)
    time = np.arange(len(positions), dtype=float) * DT
    velocity, acceleration, jerk = backward_differences(positions, DT)

    return {
        "trajectory": trajectory,
        "targets": targets,
        "positions": positions,
        "time": time,
        "velocity": velocity,
        "acceleration": acceleration,
        "jerk": jerk,
        "limits": np.asarray(trajectory.limits, dtype=float),
    }


def sample_multi_axis_trajectory():
    trajectory = MultiAxisTrajectoryGenerator(
        axis_n=3,
        pos_min=[0.0, 0.0, 0.0],
        pos_max=[100.0, 100.0, 100.0],
        init_pos=[20.0, 50.0, 10.0],
        limits=[
            [50.0, 200.0, 1000.0],
            [30.0, 120.0, 800.0],
            [80.0, 300.0, 1500.0],
        ],
    )

    targets = [
        [80.0, 20.0, 90.0],
        [10.0, 90.0, 40.0],
        [60.0, 40.0, 70.0],
    ]
    for target in targets:
        trajectory.update_target(target)

    samples = []
    for _ in range(100000):
        samples.append(trajectory.get_position(DT))
        if not trajectory.is_busy():
            break

    positions = np.asarray(samples, dtype=float)
    time = np.arange(len(positions), dtype=float) * DT

    velocity = []
    acceleration = []
    jerk = []
    for axis in range(positions.shape[1]):
        axis_velocity, axis_acceleration, axis_jerk = backward_differences(positions[:, axis], DT)
        velocity.append(axis_velocity)
        acceleration.append(axis_acceleration)
        jerk.append(axis_jerk)

    return {
        "trajectory": trajectory,
        "targets": targets,
        "positions": positions,
        "time": time,
        "velocity": np.column_stack(velocity),
        "acceleration": np.column_stack(acceleration),
        "jerk": np.column_stack(jerk),
        "limits": np.asarray(trajectory.limits, dtype=float),
    }


class TrajectoryGeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.single = sample_single_axis_trajectory()
        cls.multi = sample_multi_axis_trajectory()

    def assert_limits_met(self, signal, limit, name):
        observed = float(np.max(np.abs(signal[TRIM:])))
        self.assertLessEqual(
            observed,
            float(limit) * 1.05,
            msg=f"{name} exceeded limit: observed={observed}, limit={limit}",
        )

    def test_single_axis_reaches_final_target(self):
        data = self.single
        self.assertTrue(np.isclose(data["positions"][-1], data["targets"][-1], atol=1e-8))
        self.assertGreater(len(data["positions"]), 1)
        self.assertTrue(np.all(data["positions"] >= 0.0))
        self.assertTrue(np.all(data["positions"] <= 100.0))

    def test_single_axis_constraints(self):
        data = self.single
        limits = data["limits"]
        self.assert_limits_met(data["velocity"], limits[0], "single-axis velocity")
        self.assert_limits_met(data["acceleration"], limits[1], "single-axis acceleration")
        self.assert_limits_met(data["jerk"], limits[2], "single-axis jerk")

    def test_single_axis_rejects_negative_dt(self):
        trajectory = SingleAxisTrajectoryGenerator(
            pos_min=0.0,
            pos_max=10.0,
            init_pos=2.0,
            limits=[10.0, 20.0, 30.0],
        )
        with self.assertRaises(ValueError):
            trajectory.get_position(-0.001)

    def test_single_axis_clamps_out_of_range_targets(self):
        trajectory = SingleAxisTrajectoryGenerator(
            pos_min=0.0,
            pos_max=10.0,
            init_pos=2.0,
            limits=[10.0, 20.0, 30.0],
        )
        trajectory.update_target(50.0)
        while trajectory.is_busy():
            trajectory.get_position(0.001)
        self.assertTrue(np.isclose(trajectory.pos, 10.0, atol=1e-8))

    def test_multi_axis_reaches_final_target(self):
        data = self.multi
        self.assertTrue(np.allclose(data["positions"][-1], data["targets"][-1], atol=1e-8))
        self.assertGreater(len(data["positions"]), 1)
        self.assertTrue(np.all(data["positions"] >= 0.0))
        self.assertTrue(np.all(data["positions"] <= 100.0))

    def test_multi_axis_constraints(self):
        data = self.multi
        limits = data["limits"]
        for axis in range(limits.shape[0]):
            self.assert_limits_met(data["velocity"][:, axis], limits[axis, 0], f"multi-axis velocity axis {axis}")
            self.assert_limits_met(data["acceleration"][:, axis], limits[axis, 1], f"multi-axis acceleration axis {axis}")
            self.assert_limits_met(data["jerk"][:, axis], limits[axis, 2], f"multi-axis jerk axis {axis}")

    def test_multi_axis_rejects_negative_dt(self):
        trajectory = MultiAxisTrajectoryGenerator(
            axis_n=2,
            pos_min=[0.0, 0.0],
            pos_max=[10.0, 10.0],
            init_pos=[2.0, 2.0],
            limits=[10.0, 20.0, 30.0],
        )
        with self.assertRaises(ValueError):
            trajectory.get_position(-0.001)

    def test_multi_axis_rejects_bad_target_shape(self):
        trajectory = MultiAxisTrajectoryGenerator(
            axis_n=3,
            pos_min=[0.0, 0.0, 0.0],
            pos_max=[10.0, 10.0, 10.0],
            init_pos=[2.0, 2.0, 2.0],
            limits=[10.0, 20.0, 30.0],
        )
        with self.assertRaises(ValueError):
            trajectory.update_target([1.0, 2.0])

    def test_generate_plots(self):
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

        single = self.single
        multi = self.multi

        fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
        axes = axes.ravel()

        axes[0].plot(single["time"], single["positions"], label="position")
        axes[0].set_title("Single-axis position")
        axes[0].set_xlabel("time [s]")
        axes[0].set_ylabel("position")
        axes[0].grid(True)

        axes[1].plot(single["time"], single["velocity"], label="velocity")
        axes[1].axhline(single["limits"][0], linestyle="--", color="tab:red")
        axes[1].axhline(-single["limits"][0], linestyle="--", color="tab:red")
        axes[1].set_title("Single-axis velocity")
        axes[1].set_xlabel("time [s]")
        axes[1].set_ylabel("velocity")
        axes[1].grid(True)

        axes[2].plot(multi["time"], multi["positions"][:, 0], label="axis 0")
        axes[2].plot(multi["time"], multi["positions"][:, 1], label="axis 1")
        axes[2].plot(multi["time"], multi["positions"][:, 2], label="axis 2")
        axes[2].set_title("Multi-axis positions")
        axes[2].set_xlabel("time [s]")
        axes[2].set_ylabel("position")
        axes[2].grid(True)
        axes[2].legend()

        axes[3].plot(multi["time"], multi["velocity"][:, 0], label="axis 0")
        axes[3].plot(multi["time"], multi["velocity"][:, 1], label="axis 1")
        axes[3].plot(multi["time"], multi["velocity"][:, 2], label="axis 2")
        for axis in range(3):
            axes[3].axhline(multi["limits"][axis, 0], linestyle="--", alpha=0.4)
            axes[3].axhline(-multi["limits"][axis, 0], linestyle="--", alpha=0.4)
        axes[3].set_title("Multi-axis velocity")
        axes[3].set_xlabel("time [s]")
        axes[3].set_ylabel("velocity")
        axes[3].grid(True)
        axes[3].legend()

        output_path = ARTIFACT_DIR / "trajectory_generator_results.png"
        fig.savefig(output_path, dpi=150)
        plt.close(fig)

        self.assertTrue(output_path.exists())
        self.assertGreater(output_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
