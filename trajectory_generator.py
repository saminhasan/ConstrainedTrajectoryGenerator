"""Smooth bounded trajectory generation.

The beginner-facing API is intentionally small:

    motion = Trajectory(start=0.0, velocity=100.0, bounds=(0.0, 100.0))
    motion.move_to(80.0)
    position = motion.step(0.001)

Use ``MultiTrajectory`` for a vector of positions.  The longer
``SingleAxisTrajectoryGenerator`` and ``MultiAxisTrajectoryGenerator`` names
are kept as compatibility wrappers for older code.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from math import exp, inf
from typing import TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray


__all__ = [
    "Trajectory",
    "MultiTrajectory",
    "SingleAxisTrajectoryGenerator",
    "MultiAxisTrajectoryGenerator",
    "TrajectoryState",
    "MultiTrajectoryState",
]


FloatArray: TypeAlias = NDArray[np.float64]
ScalarOrVector: TypeAlias = float | Sequence[float] | FloatArray


_SHAPE_MAX = np.array(
    [
        2.0400000000,
        10.0378631479,
        112.7782509610,
    ],
    dtype=float,
)


class TrajectoryState(TypedDict):
    """Dictionary returned by ``Trajectory.state()``."""

    position: float
    moving: bool
    queued: int
    target: float | None
    elapsed: float
    duration: float


class MultiTrajectoryState(TypedDict):
    """Dictionary returned by ``MultiTrajectory.state()``."""

    position: FloatArray
    moving: bool
    queued: int
    target: FloatArray | None
    elapsed: float
    duration: float


class _BumpStep:
    """A smooth step from 0 to 1 with zero endpoint derivatives."""

    @staticmethod
    def value(s: float, eps: float = 1e-6) -> float:
        if s <= 0.0:
            return 0.0
        if s >= 1.0:
            return 1.0

        left = max(float(s), eps)
        right = max(1.0 - float(s), eps)
        a = exp(-1.0 / left)
        b = exp(-1.0 / right)
        total = a + b
        return a / total if total > 0.0 else float(s)


def _limits_from_keywords(
    velocity: ScalarOrVector,
    acceleration: ScalarOrVector | None,
    jerk: ScalarOrVector | None,
    axis_count: int,
) -> FloatArray:
    if jerk is not None and acceleration is None:
        raise ValueError("set acceleration before setting jerk")

    columns = [_as_vector(velocity, axis_count, "velocity")]
    if acceleration is not None:
        columns.append(_as_vector(acceleration, axis_count, "acceleration"))
    if jerk is not None:
        columns.append(_as_vector(jerk, axis_count, "jerk"))

    limits = np.column_stack(columns).astype(float)
    if np.any(limits <= 0.0):
        raise ValueError("motion limits must be greater than zero")
    return limits


def _limits_from_sequence(limits: Sequence[float] | FloatArray, axis_count: int) -> FloatArray:
    arr = np.asarray(limits, dtype=float)
    if arr.ndim == 1:
        if not 1 <= arr.shape[0] <= len(_SHAPE_MAX):
            raise ValueError("limits must contain velocity, optional acceleration, and optional jerk")
        arr = np.tile(arr, (axis_count, 1))
    elif arr.ndim != 2:
        raise ValueError("limits must be a list like [velocity, acceleration, jerk]")

    if arr.shape[0] != axis_count:
        raise ValueError(f"limits must describe {axis_count} axis/axes")
    if not 1 <= arr.shape[1] <= len(_SHAPE_MAX):
        raise ValueError("limits must include velocity and at most acceleration and jerk")
    if np.any(arr <= 0.0):
        raise ValueError("motion limits must be greater than zero")
    return arr.astype(float)


def _as_vector(value: ScalarOrVector, axis_count: int, name: str) -> FloatArray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(axis_count, float(arr), dtype=float)
    if arr.shape != (axis_count,):
        raise ValueError(f"{name} must be a number or have shape ({axis_count},), got {arr.shape}")
    return arr.astype(float)


def _duration(delta: FloatArray, limits: FloatArray) -> float:
    distance = np.abs(delta)
    if np.all(distance <= 0.0):
        return 0.0

    duration = 0.0
    for axis in range(limits.shape[0]):
        for order in range(limits.shape[1]):
            axis_distance = distance[axis]
            if axis_distance <= 0.0:
                continue

            derivative_order = order + 1
            shape_max = _SHAPE_MAX[order]
            limit = limits[axis, order]
            candidate = (axis_distance * shape_max / limit) ** (1.0 / derivative_order)
            duration = max(duration, float(candidate))
    return duration


class Trajectory:
    """Generate one smooth position command.

    Parameters
    ----------
    start:
        Initial position.
    velocity:
        Maximum speed.
    acceleration:
        Optional maximum acceleration.
    jerk:
        Optional maximum jerk.  If you set this, also set ``acceleration``.
    bounds:
        Optional ``(min_position, max_position)``.  Targets are clipped to this
        range, which is friendly for simple robot and actuator examples.
    """

    def __init__(
        self,
        start: float = 0.0,
        *,
        velocity: float,
        acceleration: float | None = None,
        jerk: float | None = None,
        bounds: tuple[float, float] | None = None,
    ) -> None:
        self._minimum = -inf if bounds is None else float(bounds[0])
        self._maximum = inf if bounds is None else float(bounds[1])
        if self._minimum > self._maximum:
            raise ValueError("bounds minimum must be <= bounds maximum")

        self._limits = _limits_from_keywords(velocity, acceleration, jerk, axis_count=1)
        self._queue: deque[float] = deque()

        self._position = self._clamp(float(start))
        self._start = self._position
        self._target = self._position
        self._distance = 0.0
        self._elapsed = 0.0
        self._duration = 0.0
        self._moving = False

    @property
    def position(self) -> float:
        return self._position

    @property
    def pos(self) -> float:
        """Compatibility alias for older examples."""

        return self._position

    @property
    def limits(self) -> FloatArray:
        return self._limits[0].copy()

    @property
    def done(self) -> bool:
        return not self._moving and not self._queue

    @property
    def moving(self) -> bool:
        return self._moving

    @property
    def active(self) -> bool:
        """Compatibility alias for older examples."""

        return self._moving

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def T(self) -> float:
        """Compatibility alias for older examples."""

        return self._duration

    @property
    def elapsed(self) -> float:
        return self._elapsed

    @property
    def t(self) -> float:
        """Compatibility alias for older examples."""

        return self._elapsed

    def move_to(self, target: float) -> None:
        """Queue a new target position."""

        self._queue.append(self._clamp(float(target)))

    def step(self, dt: float) -> float:
        """Advance by ``dt`` seconds and return the new position."""

        dt = float(dt)
        if dt < 0.0:
            raise ValueError("dt must be >= 0")

        if not self._moving:
            self._start_next()
            if not self._moving:
                return self._position

        self._elapsed += dt
        if self._elapsed >= self._duration:
            self._position = self._target
            self._elapsed = self._duration
            self._moving = False
            return self._position

        s = self._elapsed / self._duration
        self._position = self._start + self._distance * _BumpStep.value(s)
        return self._position

    def clear(self) -> None:
        """Discard queued targets.  The current move keeps running."""

        self._queue.clear()

    def state(self) -> TrajectoryState:
        return {
            "position": self._position,
            "moving": self._moving,
            "queued": len(self._queue),
            "target": self.current_target(),
            "elapsed": self._elapsed,
            "duration": self._duration,
        }

    def current_target(self) -> float | None:
        return self._target if self._moving else None

    def _clamp(self, value: float) -> float:
        return max(self._minimum, min(self._maximum, value))

    def _start_next(self) -> None:
        if not self._queue:
            return

        self._start = self._position
        self._target = self._queue.popleft()
        self._distance = self._target - self._start
        self._duration = _duration(np.array([self._distance], dtype=float), self._limits)
        self._elapsed = 0.0

        if self._duration <= 0.0:
            self._position = self._target
            self._moving = False
        else:
            self._moving = True

    # Older method names kept so existing scripts continue to run.
    def update_target(self, target: float) -> None:
        self.move_to(target)

    def get_position(self, dt: float) -> float:
        return self.step(dt)

    def clear_queue(self) -> None:
        self.clear()

    def is_busy(self) -> bool:
        return not self.done

    def is_active(self) -> bool:
        return self._moving

    def queue_size(self) -> int:
        return len(self._queue)


class MultiTrajectory:
    """Generate one smooth vector position command.

    ``start`` decides the number of axes.  Limits may be one number shared by
    every axis or a list with one value per axis.
    """

    def __init__(
        self,
        start: Sequence[float] | FloatArray,
        *,
        velocity: ScalarOrVector,
        acceleration: ScalarOrVector | None = None,
        jerk: ScalarOrVector | None = None,
        bounds: tuple[ScalarOrVector, ScalarOrVector] | None = None,
    ) -> None:
        start_array = np.asarray(start, dtype=float)
        if start_array.ndim != 1 or start_array.size == 0:
            raise ValueError("start must be a non-empty list of positions")

        self.axis_count = int(start_array.shape[0])
        self._limits = _limits_from_keywords(velocity, acceleration, jerk, self.axis_count)

        if bounds is None:
            self._minimum = np.full(self.axis_count, -inf, dtype=float)
            self._maximum = np.full(self.axis_count, inf, dtype=float)
        else:
            self._minimum = _as_vector(bounds[0], self.axis_count, "bounds minimum")
            self._maximum = _as_vector(bounds[1], self.axis_count, "bounds maximum")
        if np.any(self._minimum > self._maximum):
            raise ValueError("every bounds minimum must be <= its maximum")

        self._queue: deque[FloatArray] = deque()
        self._position = np.clip(start_array, self._minimum, self._maximum).astype(float)
        self._start = self._position.copy()
        self._target = self._position.copy()
        self._delta = np.zeros(self.axis_count, dtype=float)
        self._elapsed = 0.0
        self._duration = 0.0
        self._moving = False

    @property
    def position(self) -> FloatArray:
        return self._position.copy()

    @property
    def pos(self) -> FloatArray:
        """Compatibility alias for older examples."""

        return self.position

    @property
    def limits(self) -> FloatArray:
        return self._limits.copy()

    @property
    def done(self) -> bool:
        return not self._moving and not self._queue

    @property
    def moving(self) -> bool:
        return self._moving

    @property
    def active(self) -> bool:
        """Compatibility alias for older examples."""

        return self._moving

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def T(self) -> float:
        """Compatibility alias for older examples."""

        return self._duration

    @property
    def elapsed(self) -> float:
        return self._elapsed

    @property
    def t(self) -> float:
        """Compatibility alias for older examples."""

        return self._elapsed

    def move_to(self, target: Sequence[float] | FloatArray) -> None:
        """Queue a new target position."""

        target_array = _as_vector(target, self.axis_count, "target")
        self._queue.append(np.clip(target_array, self._minimum, self._maximum))

    def step(self, dt: float) -> FloatArray:
        """Advance by ``dt`` seconds and return the new position."""

        dt = float(dt)
        if dt < 0.0:
            raise ValueError("dt must be >= 0")

        if not self._moving:
            self._start_next()
            if not self._moving:
                return self.position

        self._elapsed += dt
        if self._elapsed >= self._duration:
            self._position = self._target.copy()
            self._elapsed = self._duration
            self._moving = False
            return self.position

        s = self._elapsed / self._duration
        self._position = self._start + self._delta * _BumpStep.value(s)
        return self.position

    def clear(self) -> None:
        """Discard queued targets.  The current move keeps running."""

        self._queue.clear()

    def state(self) -> MultiTrajectoryState:
        return {
            "position": self.position,
            "moving": self._moving,
            "queued": len(self._queue),
            "target": self.current_target(),
            "elapsed": self._elapsed,
            "duration": self._duration,
        }

    def current_target(self) -> FloatArray | None:
        return self._target.copy() if self._moving else None

    def _start_next(self) -> None:
        if not self._queue:
            return

        self._start = self._position.copy()
        self._target = self._queue.popleft()
        self._delta = self._target - self._start
        self._duration = _duration(self._delta, self._limits)
        self._elapsed = 0.0

        if self._duration <= 0.0:
            self._position = self._target.copy()
            self._moving = False
        else:
            self._moving = True

    # Older method names kept so existing scripts continue to run.
    def update_target(self, target: Sequence[float] | FloatArray) -> None:
        self.move_to(target)

    def get_position(self, dt: float) -> FloatArray:
        return self.step(dt)

    def clear_queue(self) -> None:
        self.clear()

    def is_busy(self) -> bool:
        return not self.done

    def is_active(self) -> bool:
        return self._moving

    def queue_size(self) -> int:
        return len(self._queue)


class SingleAxisTrajectoryGenerator(Trajectory):
    """Compatibility wrapper for the original single-axis class name."""

    def __init__(
        self,
        pos_min: float,
        pos_max: float,
        init_pos: float,
        limits: Sequence[float] | FloatArray,
        **_: object,
    ) -> None:
        limit_array = _limits_from_sequence(limits, axis_count=1)[0]
        super().__init__(
            start=init_pos,
            velocity=float(limit_array[0]),
            acceleration=float(limit_array[1]) if len(limit_array) > 1 else None,
            jerk=float(limit_array[2]) if len(limit_array) > 2 else None,
            bounds=(pos_min, pos_max),
        )


class MultiAxisTrajectoryGenerator(MultiTrajectory):
    """Compatibility wrapper for the original multi-axis class name."""

    def __init__(
        self,
        axis_n: int,
        pos_min: ScalarOrVector,
        pos_max: ScalarOrVector,
        init_pos: Sequence[float] | FloatArray,
        limits: Sequence[float] | Sequence[Sequence[float]] | FloatArray,
        **_: object,
    ) -> None:
        axis_count = int(axis_n)
        start = _as_vector(init_pos, axis_count, "init_pos")
        limit_array = _limits_from_sequence(limits, axis_count)
        acceleration: FloatArray | None = limit_array[:, 1] if limit_array.shape[1] > 1 else None
        jerk: FloatArray | None = limit_array[:, 2] if limit_array.shape[1] > 2 else None
        super().__init__(
            start=start,
            velocity=limit_array[:, 0],
            acceleration=acceleration,
            jerk=jerk,
            bounds=(pos_min, pos_max),
        )
