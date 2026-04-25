# Constrained Trajectory Generator

This project generates smooth position commands that stay inside velocity, acceleration, and jerk limits.

## Public Files

- `trajectory_generator.py` is the main library module and also includes a built-in demo when run directly.
- `main.py` is a console entry point that runs both single-axis and multi-axis examples.
- `demo.py` runs both generators, trims startup transients, and shows plots.

## Class Names

- `SingleAxisTrajectoryGenerator` for one position value.
- `MultiAxisTrajectoryGenerator` for a vector of positions.

## Quick Start

1. Install the dependencies:

```bash
pip install numpy sympy scipy matplotlib
```

2. Run the console example:

```bash
python main.py
```

3. Run the plotting demo:

```bash
python demo.py
```

4. Run the module demo directly:

```bash
python trajectory_generator.py
```

## Single Axis Usage

```python
from trajectory_generator import SingleAxisTrajectoryGenerator

trajectory = SingleAxisTrajectoryGenerator(
    pos_min=0.0,
    pos_max=100.0,
    init_pos=2.0,
    limits=[100.0, 500.0, 1000.0],
)

trajectory.update_target(100.0)

while trajectory.is_busy():
    position = trajectory.get_position(0.001)
    print(position)
```

## Multi Axis Usage

```python
from trajectory_generator import MultiAxisTrajectoryGenerator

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

trajectory.update_target([80.0, 20.0, 90.0])

while trajectory.is_busy():
    pose = trajectory.get_position(0.001)
    print(pose)
```

## Plot Output

The demo trims the first few samples before plotting so the startup transient does not dominate the figure.
