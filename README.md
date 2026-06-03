# Constrained Trajectory Generator

Generate smooth position commands that obey velocity, acceleration, and jerk
limits.  The library is meant to be easy to use from ordinary Python scripts.

## Install

```bash
pip install numpy matplotlib scipy
```

`numpy` is the only dependency needed by the library.  `matplotlib` and `scipy`
are only used by `demo.py` and the tests.

## One Axis

```python
from trajectory_generator import Trajectory

motion = Trajectory(
    start=2.0,
    velocity=100.0,
    acceleration=500.0,
    jerk=1000.0,
    bounds=(0.0, 100.0),
)

motion.move_to(80.0)

while not motion.done:
    position = motion.step(0.001)
    print(position)
```

## Multiple Axes

```python
from trajectory_generator import MultiTrajectory

motion = MultiTrajectory(
    start=[20.0, 50.0, 10.0],
    velocity=[50.0, 30.0, 80.0],
    acceleration=[200.0, 120.0, 300.0],
    jerk=[1000.0, 800.0, 1500.0],
    bounds=([0.0, 0.0, 0.0], [100.0, 100.0, 100.0]),
)

motion.move_to([80.0, 20.0, 90.0])

while not motion.done:
    position = motion.step(0.001)
    print(position)
```

## API

- `Trajectory(...)` is for one position value.
- `MultiTrajectory(...)` is for a list of position values.
- `move_to(target)` queues a target.
- `step(dt)` advances time by `dt` seconds and returns the new position.
- `done` is `True` when the current move and the queue are finished.
- `clear()` removes queued targets.
- `state()` returns a small status dictionary.

Targets outside `bounds` are clipped into range.  If you only care about speed,
set only `velocity`.  Add `acceleration` and `jerk` when your motor, actuator,
or simulation has those limits too.

Older names still work:

- `SingleAxisTrajectoryGenerator`
- `MultiAxisTrajectoryGenerator`
- `update_target(...)`
- `get_position(dt)`
- `is_busy()`

## Run Examples

```bash
python main.py
python demo.py
python -m unittest discover -s tests -v
```

For the math behind the generator, read [MATH.md](MATH.md).
