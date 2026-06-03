"""Small console example."""

from __future__ import annotations

from trajectory_generator import MultiTrajectory, Trajectory


def run_single_axis_example() -> None:
    motion = Trajectory(
        start=2.0,
        velocity=100.0,
        acceleration=500.0,
        jerk=1000.0,
        bounds=(0.0, 100.0),
    )
    motion.move_to(100.0)
    motion.move_to(10.0)
    motion.move_to(60.0)

    dt = 0.001
    samples: list[float] = []
    while not motion.done:
        samples.append(motion.step(dt))

    print("Single-axis example")
    print(f"Final position: {samples[-1]:.6f}")
    print(f"Samples: {len(samples)}")


def run_multi_axis_example() -> None:
    motion = MultiTrajectory(
        start=[20.0, 50.0, 10.0],
        velocity=[50.0, 30.0, 80.0],
        acceleration=[200.0, 120.0, 300.0],
        jerk=[1000.0, 800.0, 1500.0],
        bounds=([0.0, 0.0, 0.0], [100.0, 100.0, 100.0]),
    )
    motion.move_to([80.0, 20.0, 90.0])
    motion.move_to([10.0, 90.0, 40.0])
    motion.move_to([60.0, 40.0, 70.0])

    dt = 0.001
    samples = []
    while not motion.done:
        samples.append(motion.step(dt))

    print("\nMulti-axis example")
    print(f"Final position: {samples[-1]}")
    print(f"Samples: {len(samples)}")


def main() -> None:
    run_single_axis_example()
    run_multi_axis_example()


if __name__ == "__main__":
    main()
