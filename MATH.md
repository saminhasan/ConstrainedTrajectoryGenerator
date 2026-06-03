# How the Trajectory Math Works

This library moves from a start position `p0` to a target position `p1` by
scaling one smooth step curve.

## The Smooth Step

Let `s` be normalized time:

```text
s = t / T
```

Here `t` is elapsed time and `T` is the total move duration.  During a move,
`s` goes from `0` to `1`.

The library uses this bump step:

```text
S(s) = exp(-1 / s) / (exp(-1 / s) + exp(-1 / (1 - s)))
```

with endpoint guards:

```text
S(s) = 0 when s <= 0
S(s) = 1 when s >= 1
```

This curve is useful because it starts and ends gently.  Its derivatives are
zero at both ends, so velocity, acceleration, and jerk all settle smoothly.

## Position

For one axis:

```text
D = p1 - p0
p(t) = p0 + D S(t / T)
```

`D` is the move distance.  `S(t / T)` is the progress fraction.

For multiple axes, the same formula is applied to every axis with the same
duration `T`.  This keeps the axes synchronized, so they start together and end
together.

## Velocity, Acceleration, And Jerk

Differentiate the position equation.  Because `s = t / T`, every derivative
adds one factor of `1 / T`.

Velocity:

```text
dp/dt = D S'(s) / T
```

Acceleration:

```text
d2p/dt2 = D S''(s) / T^2
```

Jerk:

```text
d3p/dt3 = D S'''(s) / T^3
```

The largest possible derivative magnitudes of the chosen step shape are
precomputed with a small safety margin:

```text
max |S'(s)|   = 2.0400000000
max |S''(s)|  = 10.0378631479
max |S'''(s)| = 112.7782509610
```

These constants describe the shape only.  Distance and duration are handled
separately.

## Choosing The Duration

Suppose the user sets these limits:

```text
velocity <= Vmax
acceleration <= Amax
jerk <= Jmax
```

The duration must be large enough for every enabled limit.

Velocity requires:

```text
|D| max|S'| / T <= Vmax
T >= |D| max|S'| / Vmax
```

Acceleration requires:

```text
|D| max|S''| / T^2 <= Amax
T >= sqrt(|D| max|S''| / Amax)
```

Jerk requires:

```text
|D| max|S'''| / T^3 <= Jmax
T >= cbrt(|D| max|S'''| / Jmax)
```

The library computes all required durations and uses the largest one:

```text
T = max(T_velocity, T_acceleration, T_jerk)
```

For multi-axis moves, it computes these requirements for every axis and still
uses the largest `T`.  That makes every axis respect its own limits while
finishing at the same time.

## What Bounds Do

Bounds are not part of the curve math.  They are a convenience layer:

```text
target = min(max(target, lower_bound), upper_bound)
```

This keeps beginner examples from accidentally commanding an impossible
position.

## Important Tradeoff

The generated trajectory is smooth and easy to reason about, but it is not a
time-optimal industrial motion planner.  It chooses a conservative duration
from the derivative limits and follows one fixed smooth curve.
