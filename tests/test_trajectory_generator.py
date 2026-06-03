from __future__ import annotations

import unittest

import numpy as np
from numpy.typing import NDArray
from scipy.signal import lfilter

from trajectory_generator import (
    MultiAxisTrajectoryGenerator,
    MultiTrajectory,
    SingleAxisTrajectoryGenerator,
    Trajectory,
)


FloatArray = NDArray[np.float64]
DT = 0.001
TRIM = 20


def backward_differences(values: FloatArray, dt: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    velocity = lfilter(np.array([25, -48, 36, -16, 3], dtype=float) / (12.0 * dt), [1.0], values)
    acceleration = lfilter(np.array([35, -104, 114, -56, 11], dtype=float) / (12.0 * dt**2), [1.0], values)
    jerk = lfilter(np.array([5, -18, 24, -14, 3], dtype=float) / (2.0 * dt**3), [1.0], values)
    return velocity.astype(float), acceleration.astype(float), jerk.astype(float)


def sample_single_axis_trajectory() -> dict[str, object]:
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

    samples: list[float] = []
    while not motion.done:
        samples.append(motion.step(DT))

    positions = np.asarray(samples, dtype=float)
    velocity, acceleration, jerk = backward_differences(positions, DT)

    return {
        "motion": motion,
        "targets": targets,
        "positions": positions,
        "velocity": velocity,
        "acceleration": acceleration,
        "jerk": jerk,
        "limits": motion.limits,
    }


def sample_multi_axis_trajectory() -> dict[str, object]:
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
    derivatives = [backward_differences(positions[:, axis], DT) for axis in range(positions.shape[1])]

    return {
        "motion": motion,
        "targets": targets,
        "positions": positions,
        "velocity": np.column_stack([item[0] for item in derivatives]),
        "acceleration": np.column_stack([item[1] for item in derivatives]),
        "jerk": np.column_stack([item[2] for item in derivatives]),
        "limits": motion.limits,
    }


class TrajectoryGeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.single = sample_single_axis_trajectory()
        cls.multi = sample_multi_axis_trajectory()

    def assert_limits_met(self, signal: FloatArray, limit: float, name: str) -> None:
        observed = float(np.max(np.abs(signal[TRIM:])))
        self.assertLessEqual(
            observed,
            float(limit) * 1.05,
            msg=f"{name} exceeded limit: observed={observed}, limit={limit}",
        )

    def test_single_axis_reaches_final_target(self) -> None:
        positions = self.single["positions"]
        targets = self.single["targets"]
        self.assertIsInstance(positions, np.ndarray)
        self.assertTrue(np.isclose(positions[-1], targets[-1], atol=1e-8))
        self.assertGreater(len(positions), 1)
        self.assertTrue(np.all(positions >= 0.0))
        self.assertTrue(np.all(positions <= 100.0))

    def test_single_axis_constraints(self) -> None:
        limits = self.single["limits"]
        self.assertIsInstance(limits, np.ndarray)
        self.assert_limits_met(self.single["velocity"], float(limits[0]), "single-axis velocity")
        self.assert_limits_met(self.single["acceleration"], float(limits[1]), "single-axis acceleration")
        self.assert_limits_met(self.single["jerk"], float(limits[2]), "single-axis jerk")

    def test_single_axis_rejects_negative_dt(self) -> None:
        motion = Trajectory(start=2.0, velocity=10.0, acceleration=20.0, jerk=30.0, bounds=(0.0, 10.0))
        with self.assertRaises(ValueError):
            motion.step(-0.001)

    def test_single_axis_clamps_out_of_range_targets(self) -> None:
        motion = Trajectory(start=2.0, velocity=10.0, acceleration=20.0, jerk=30.0, bounds=(0.0, 10.0))
        motion.move_to(50.0)
        while not motion.done:
            motion.step(0.001)
        self.assertTrue(np.isclose(motion.position, 10.0, atol=1e-8))

    def test_multi_axis_reaches_final_target(self) -> None:
        positions = self.multi["positions"]
        targets = self.multi["targets"]
        self.assertIsInstance(positions, np.ndarray)
        self.assertTrue(np.allclose(positions[-1], targets[-1], atol=1e-8))
        self.assertGreater(len(positions), 1)
        self.assertTrue(np.all(positions >= 0.0))
        self.assertTrue(np.all(positions <= 100.0))

    def test_multi_axis_constraints(self) -> None:
        limits = self.multi["limits"]
        self.assertIsInstance(limits, np.ndarray)
        for axis in range(limits.shape[0]):
            self.assert_limits_met(self.multi["velocity"][:, axis], float(limits[axis, 0]), f"multi-axis velocity {axis}")
            self.assert_limits_met(
                self.multi["acceleration"][:, axis],
                float(limits[axis, 1]),
                f"multi-axis acceleration {axis}",
            )
            self.assert_limits_met(self.multi["jerk"][:, axis], float(limits[axis, 2]), f"multi-axis jerk {axis}")

    def test_multi_axis_rejects_negative_dt(self) -> None:
        motion = MultiTrajectory(
            start=[2.0, 2.0],
            velocity=10.0,
            acceleration=20.0,
            jerk=30.0,
            bounds=([0.0, 0.0], [10.0, 10.0]),
        )
        with self.assertRaises(ValueError):
            motion.step(-0.001)

    def test_multi_axis_rejects_bad_target_shape(self) -> None:
        motion = MultiTrajectory(
            start=[2.0, 2.0, 2.0],
            velocity=10.0,
            acceleration=20.0,
            jerk=30.0,
            bounds=([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]),
        )
        with self.assertRaises(ValueError):
            motion.move_to([1.0, 2.0])

    def test_compatibility_class_names_still_work(self) -> None:
        single = SingleAxisTrajectoryGenerator(
            pos_min=0.0,
            pos_max=10.0,
            init_pos=1.0,
            limits=[5.0, 10.0, 20.0],
        )
        single.update_target(8.0)
        while single.is_busy():
            single.get_position(DT)
        self.assertTrue(np.isclose(single.pos, 8.0))

        multi = MultiAxisTrajectoryGenerator(
            axis_n=2,
            pos_min=[0.0, 0.0],
            pos_max=[10.0, 10.0],
            init_pos=[1.0, 2.0],
            limits=[5.0, 10.0, 20.0],
        )
        multi.update_target([8.0, 9.0])
        while multi.is_busy():
            multi.get_position(DT)
        self.assertTrue(np.allclose(multi.pos, [8.0, 9.0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
