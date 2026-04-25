from collections import deque
from math import exp

import numpy as np
import sympy as sp
from scipy.optimize import minimize_scalar


class BumpStep:
    _shape_cache = {}

    @staticmethod
    def eval(s, eps=1e-6):
        if s <= 0.0:
            return 0.0
        if s >= 1.0:
            return 1.0

        sp_ = eps if s < eps else s
        sm_ = eps if (1.0 - s) < eps else (1.0 - s)

        a = exp(-1.0 / sp_)
        b = exp(-1.0 / sm_)
        den = a + b

        return a / den if den > 0.0 else s

    @staticmethod
    def sympy_expr(s):
        # Same bump definition as eval(), without endpoint guards.
        return sp.exp(-1 / s) / (sp.exp(-1 / s) + sp.exp(-1 / (1 - s))) # pyright: ignore[reportOperatorIssue]

        # Compact equivalent if SymPy gets slow:
        # return 1 / (1 + sp.exp((1 - 2 * s) / (s * (1 - s))))

    @classmethod
    def shape_max(cls, nmax, search_eps=1e-4, grid=20001, safety=1.02):
        key = (int(nmax), float(search_eps), int(grid), float(safety))

        if key in cls._shape_cache:
            return cls._shape_cache[key].copy()

        s = sp.symbols("s", real=True)
        expr = cls.sympy_expr(s)

        funcs = []
        for _ in range(nmax):
            expr = sp.diff(expr, s)
            funcs.append(sp.lambdify(s, expr, "numpy"))

        xs = np.linspace(search_eps, 1.0 - search_eps, grid)
        out = []

        for order, fn in enumerate(funcs, start=1):
            with np.errstate(all="ignore"):
                y = np.abs(fn(xs))

            y = np.asarray(y, dtype=float)
            y[~np.isfinite(y)] = 0.0

            mid = y[1:-1]
            loc = np.where((mid >= y[:-2]) & (mid >= y[2:]))[0] + 1
            loc = np.unique(np.r_[loc, int(np.argmax(y))])

            best = float(np.max(y))

            for i in loc:
                a = xs[max(i - 1, 0)]
                b = xs[min(i + 1, len(xs) - 1)]

                if b <= a:
                    continue

                def obj(x):
                    with np.errstate(all="ignore"):
                        v = fn(x)
                    v = abs(float(v))
                    return -v if np.isfinite(v) else 1e300

                res = minimize_scalar(obj, bounds=(a, b), method="bounded")

                if bool(getattr(res, "success", False)):
                    val = -float(getattr(res, "fun", np.nan))
                    if np.isfinite(val):
                        best = max(best, val)

            out.append(best * safety)

        arr = np.asarray(out, dtype=float)
        cls._shape_cache[key] = arr.copy()

        print("Bump derivative shape constants:")
        for i, v in enumerate(arr, start=1):
            name = {1: "vel", 2: "acc", 3: "jerk", 4: "snap"}.get(i, f"d{i}")
            print(f"  max |S^{i}|  ({name:>4}) = {v:.12g}")

        return arr


class SingleAxisTrajectoryGenerator:
    def __init__(
        self,
        pos_min,
        pos_max,
        init_pos,
        limits,
        eps=1e-6,
        search_eps=1e-4,
        search_grid=20001,
        safety=1.02,
        shape_max=None,
    ):
        self.pos_min = float(pos_min)
        self.pos_max = float(pos_max)
        self.pos = self._clamp(init_pos)

        self.limits = np.asarray(limits, dtype=float)

        if len(self.limits) < 1 or self.limits[0] <= 0:
            raise ValueError("limits[0] must be velocity limit > 0")

        if np.any(self.limits <= 0):
            raise ValueError("all derivative limits must be > 0")

        self.eps = float(eps)
        self.q = deque()

        self.active = False
        self.t = 0.0
        self.T = 0.0

        self.p0 = self.pos
        self.p1 = self.pos
        self.dp = 0.0

        if shape_max is None:
            self.shape_max = BumpStep.shape_max(
                nmax=len(self.limits),
                search_eps=search_eps,
                grid=search_grid,
                safety=safety,
            )
        else:
            self.shape_max = np.asarray(shape_max, dtype=float)
            if len(self.shape_max) < len(self.limits):
                raise ValueError("shape_max must have at least len(limits) values")

    def _clamp(self, x):
        return max(self.pos_min, min(self.pos_max, float(x)))

    def S(self, s):
        return BumpStep.eval(s, self.eps)

    def _duration(self, dist):
        d = abs(float(dist))

        if d <= 0.0:
            return 0.0

        T = 0.0

        for i, lim in enumerate(self.limits):
            n = i + 1
            m = self.shape_max[i]

            # max |p^(n)| = |D| / T^n * max |S^(n)|
            Ti = (d * m / lim) ** (1.0 / n)
            T = max(T, Ti)

        return T

    def update_target(self, target):
        self.q.append(self._clamp(target))

    def clear_queue(self):
        self.q.clear()

    def _start_next(self):
        if not self.q:
            return

        self.p0 = self.pos
        self.p1 = self.q.popleft()
        self.dp = self.p1 - self.p0

        self.T = self._duration(self.dp)
        self.t = 0.0

        if self.T <= 0.0:
            self.pos = self.p1
            self.active = False
        else:
            self.active = True

    def get_position(self, dt):
        dt = float(dt)

        if dt < 0.0:
            raise ValueError("dt must be >= 0")

        if not self.active:
            self._start_next()
            if not self.active:
                return self.pos

        self.t += dt

        if self.t >= self.T:
            self.pos = self.p1
            self.t = self.T
            self.active = False
            return self.pos

        s = self.t / self.T
        self.pos = self.p0 + self.dp * self.S(s)

        return self.pos

    def is_busy(self):
        return self.active or bool(self.q)

    def is_active(self):
        return self.active

    def queue_size(self):
        return len(self.q)

    def current_target(self):
        return self.p1 if self.active else None

    def state(self):
        return {
            "pos": self.pos,
            "active": self.active,
            "queue_size": len(self.q),
            "target": self.current_target(),
            "t": self.t,
            "T": self.T,
        }


class MultiAxisTrajectoryGenerator:
    def __init__(
        self,
        axis_n,
        pos_min,
        pos_max,
        init_pos,
        limits,
        eps=1e-6,
        search_eps=1e-4,
        search_grid=20001,
        safety=1.02,
        shape_max=None,
    ):
        self.axis_n = int(axis_n)

        self.pos_min = self._vec(pos_min)
        self.pos_max = self._vec(pos_max)
        self.pos = np.clip(self._vec(init_pos), self.pos_min, self.pos_max)

        self.limits = np.asarray(limits, dtype=float)

        # limits can be:
        # [vel, acc, jerk]
        # or
        # [[v0, a0, j0], [v1, a1, j1], ...]
        if self.limits.ndim == 1:
            if len(self.limits) < 1:
                raise ValueError("velocity limit required")
            self.limits = np.tile(self.limits, (self.axis_n, 1))

        if self.limits.shape[0] != self.axis_n:
            raise ValueError("limits axis count mismatch")

        if np.any(self.limits <= 0):
            raise ValueError("all limits must be > 0")

        self.deriv_n = self.limits.shape[1]

        self.eps = float(eps)
        self.q = deque()

        self.active = False
        self.t = 0.0
        self.T = 0.0

        self.p0 = self.pos.copy()
        self.p1 = self.pos.copy()
        self.dp = np.zeros(self.axis_n, dtype=float)

        if shape_max is None:
            self.shape_max = BumpStep.shape_max(
                nmax=self.deriv_n,
                search_eps=search_eps,
                grid=search_grid,
                safety=safety,
            )
        else:
            self.shape_max = np.asarray(shape_max, dtype=float)
            if len(self.shape_max) < self.deriv_n:
                raise ValueError("shape_max must have at least number of derivative limits")

    def _vec(self, x):
        arr = np.asarray(x, dtype=float)

        if arr.ndim == 0:
            arr = np.full(self.axis_n, float(arr), dtype=float)

        if arr.shape != (self.axis_n,):
            raise ValueError(f"expected shape ({self.axis_n},), got {arr.shape}")

        return arr

    def S(self, s):
        return BumpStep.eval(s, self.eps)

    def _duration(self, dp):
        dp = np.abs(np.asarray(dp, dtype=float))

        if np.all(dp <= 0.0):
            return 0.0

        T = 0.0

        for axis in range(self.axis_n):
            d = dp[axis]

            if d <= 0.0:
                continue

            for i in range(self.deriv_n):
                n = i + 1
                m = self.shape_max[i]
                lim = self.limits[axis, i]

                # max |p_axis^(n)| = |D_axis| / T^n * max |S^(n)|
                Ti = (d * m / lim) ** (1.0 / n)
                T = max(T, Ti)

        return T

    def update_target(self, target):
        target = np.clip(self._vec(target), self.pos_min, self.pos_max)
        self.q.append(target)

    def clear_queue(self):
        self.q.clear()

    def _start_next(self):
        if not self.q:
            return

        self.p0 = self.pos.copy()
        self.p1 = self.q.popleft()
        self.dp = self.p1 - self.p0

        self.T = self._duration(self.dp)
        self.t = 0.0

        if self.T <= 0.0:
            self.pos = self.p1.copy()
            self.active = False
        else:
            self.active = True

    def get_position(self, dt):
        dt = float(dt)

        if dt < 0.0:
            raise ValueError("dt must be >= 0")

        if not self.active:
            self._start_next()
            if not self.active:
                return self.pos.copy()

        self.t += dt

        if self.t >= self.T:
            self.pos = self.p1.copy()
            self.t = self.T
            self.active = False
            return self.pos.copy()

        s = self.t / self.T
        self.pos = self.p0 + self.dp * self.S(s)

        return self.pos.copy()

    def is_busy(self):
        return self.active or bool(self.q)

    def is_active(self):
        return self.active

    def queue_size(self):
        return len(self.q)

    def current_target(self):
        return self.p1.copy() if self.active else None

    def state(self):
        return {
            "pos": self.pos.copy(),
            "active": self.active,
            "queue_size": len(self.q),
            "target": self.current_target(),
            "t": self.t,
            "T": self.T,
        }


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from scipy.signal import lfilter

    trajectory_s = SingleAxisTrajectoryGenerator(
        pos_min=0.0,
        pos_max=100.0,
        init_pos=2.0,
        limits=[100.0, 500.0, 1000.0],
    )

    trajectory_s.update_target(90.0)

    dt = 0.001
    pos = []

    while trajectory_s.is_busy():
        pos.append(trajectory_s.get_position(dt))

    pos = np.asarray(pos, dtype=float)
    t = np.arange(len(pos)) * dt

    b_vel = np.array([25, -48, 36, -16, 3], dtype=float) / (12.0 * dt)
    b_acc = np.array([35, -104, 114, -56, 11], dtype=float) / (12.0 * dt**2)
    b_jerk = np.array([5, -18, 24, -14, 3], dtype=float) / (2.0 * dt**3)

    vel = lfilter(b_vel, [1.0], pos)
    acc = lfilter(b_acc, [1.0], pos)
    jerk = lfilter(b_jerk, [1.0], pos)

    trim = 20

    tt = t[trim:]
    vel_check = vel[trim:]
    acc_check = acc[trim:]
    jerk_check = jerk[trim:]

    vmax = float(np.max(np.abs(vel_check)))
    amax = float(np.max(np.abs(acc_check)))
    jmax = float(np.max(np.abs(jerk_check)))

    limits = trajectory_s.limits

    print("\nMove:")
    print(f"  from       = 2.0")
    print(f"  to         = 90.0")
    print(f"  distance   = {90.0 - 2.0}")
    print(f"  duration   = {len(pos) * dt:.6f} s")
    print(f"  planned T  = {trajectory_s.T:.6f} s")
    print(f"  samples    = {len(pos)}")

    print("\nDerivative limit check:")
    print(f"  velocity max     = {vmax:.6f}   limit = {limits[0]:.6f}   utilization = {vmax / limits[0]:.3f}")
    print(f"  acceleration max = {amax:.6f}   limit = {limits[1]:.6f}   utilization = {amax / limits[1]:.3f}")
    print(f"  jerk max         = {jmax:.6f}   limit = {limits[2]:.6f}   utilization = {jmax / limits[2]:.3f}")

    plt.figure()
    plt.plot(t, pos)
    plt.xlabel("time [s]")
    plt.ylabel("position")
    plt.title("Position Command")
    plt.grid(True)

    plt.figure()
    plt.plot(tt, vel_check)
    plt.axhline(limits[0], linestyle="--")
    plt.axhline(-limits[0], linestyle="--")
    plt.xlabel("time [s]")
    plt.ylabel("velocity")
    plt.title("Velocity")
    plt.grid(True)

    plt.figure()
    plt.plot(tt, acc_check)
    plt.axhline(limits[1], linestyle="--")
    plt.axhline(-limits[1], linestyle="--")
    plt.xlabel("time [s]")
    plt.ylabel("acceleration")
    plt.title("Acceleration")
    plt.grid(True)

    plt.figure()
    plt.plot(tt, jerk_check)
    plt.axhline(limits[2], linestyle="--")
    plt.axhline(-limits[2], linestyle="--")
    plt.xlabel("time [s]")
    plt.ylabel("jerk")
    plt.title("Jerk")
    plt.grid(True)

    plt.show()


    axis_n = 3

    trajectory_m = MultiAxisTrajectoryGenerator(
        axis_n=axis_n,
        pos_min=[0.0, 0.0, 0.0],
        pos_max=[100.0, 100.0, 100.0],
        init_pos=[20.0, 50.0, 10.0],
        limits=[
            [50.0, 200.0, 1000.0],   # axis 0: vel, acc, jerk
            [30.0, 120.0, 800.0],    # axis 1
            [80.0, 300.0, 1500.0],   # axis 2
        ],
    )

    trajectory_m.update_target([80.0, 20.0, 90.0])
    trajectory_m.update_target([10.0, 90.0, 40.0])
    trajectory_m.update_target([60.0, 40.0, 70.0])

    dt = 0.001
    pos = []

    while trajectory_m.is_busy():
        p = trajectory_m.get_position(dt)
        pos.append(p)


    pos = np.asarray(pos, dtype=float)
    t = np.arange(len(pos)) * dt

    b_vel = np.array([25, -48, 36, -16, 3], dtype=float) / (12.0 * dt)
    b_acc = np.array([35, -104, 114, -56, 11], dtype=float) / (12.0 * dt**2)
    b_jerk = np.array([5, -18, 24, -14, 3], dtype=float) / (2.0 * dt**3)

    vel = np.column_stack([lfilter(b_vel, [1.0], pos[:, i]) for i in range(axis_n)])
    acc = np.column_stack([lfilter(b_acc, [1.0], pos[:, i]) for i in range(axis_n)])
    jerk = np.column_stack([lfilter(b_jerk, [1.0], pos[:, i]) for i in range(axis_n)])

    trim = 20
    tt = t[trim:]

    print("\nDerivative limit check:")
    for ax in range(axis_n):
        vmax = float(np.max(np.abs(vel[trim:, ax])))
        amax = float(np.max(np.abs(acc[trim:, ax])))
        jmax = float(np.max(np.abs(jerk[trim:, ax])))

        print(f"\nAxis {ax}:")
        print(f"  velocity max     = {vmax:.6f}   limit = {trajectory_m.limits[ax, 0]:.6f}   pass = {vmax <= trajectory_m.limits[ax, 0]}")
        print(f"  acceleration max = {amax:.6f}   limit = {trajectory_m.limits[ax, 1]:.6f}   pass = {amax <= trajectory_m.limits[ax, 1]}")
        print(f"  jerk max         = {jmax:.6f}   limit = {trajectory_m.limits[ax, 2]:.6f}   pass = {jmax <= trajectory_m   .limits[ax, 2]}")

    print("\nMove finished:")
    print(f"  final pose = {pos[-1]}")
    print(f"  samples    = {len(pos)}")
    print(f"  duration   = {len(pos) * dt:.6f} s")

    plt.figure()
    plt.plot(t, pos)
    plt.xlabel("time [s]")
    plt.ylabel("position")
    plt.title("Multi-Axis Position Command")
    plt.grid(True)
    plt.show()

    colors = [
        "tab:blue",
        "tab:orange",
        "tab:green",
        "tab:red",
        "tab:purple",
        "tab:brown",
        "tab:pink",
        "tab:gray",
        "tab:olive",
        "tab:cyan",
    ]

    plt.figure()
    for ax in range(axis_n):
        c = colors[ax % len(colors)]
        plt.plot(t, pos[:, ax], label=f"axis {ax}", color=c)
    plt.xlabel("time [s]")
    plt.ylabel("position")
    plt.title("Multi-Axis Position Command")
    plt.grid(True)
    plt.legend()

    plt.figure()
    for ax in range(axis_n):
        c = colors[ax % len(colors)]
        plt.plot(tt, vel[trim:, ax], label=f"axis {ax}", color=c)
        plt.axhline(trajectory_m.limits[ax, 0], linestyle="--", color=c, alpha=0.7)
        plt.axhline(-trajectory_m.limits[ax, 0], linestyle="--", color=c, alpha=0.7)
    plt.xlabel("time [s]")
    plt.ylabel("velocity")
    plt.title("Velocity Check")
    plt.grid(True)
    plt.legend()

    plt.figure()
    for ax in range(axis_n):
        c = colors[ax % len(colors)]
        plt.plot(tt, acc[trim:, ax], label=f"axis {ax}", color=c)
        plt.axhline(trajectory_m.limits[ax, 1], linestyle="--", color=c, alpha=0.7)
        plt.axhline(-trajectory_m.limits[ax, 1], linestyle="--", color=c, alpha=0.7)
    plt.xlabel("time [s]")
    plt.ylabel("acceleration")
    plt.title("Acceleration Check")
    plt.grid(True)
    plt.legend()

    plt.figure()
    for ax in range(axis_n):
        c = colors[ax % len(colors)]
        plt.plot(tt, jerk[trim:, ax], label=f"axis {ax}", color=c)
        plt.axhline(trajectory_m.limits[ax, 2], linestyle="--", color=c, alpha=0.7)
        plt.axhline(-trajectory_m.limits[ax, 2], linestyle="--", color=c, alpha=0.7)
    plt.xlabel("time [s]")
    plt.ylabel("jerk")
    plt.title("Jerk Check")
    plt.grid(True)
    plt.legend()

    plt.show()
