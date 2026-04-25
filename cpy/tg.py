from collections import deque
from math import exp
import numpy as np
import sympy as sp
from scipy.optimize import minimize_scalar


class SingleAxisBumpTrajectoryGenerator:
    _shape_cache = {}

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
            self.shape_max = self._calc_shape_max(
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

    # C∞ bump step, normalized input s in [0, 1]
    def S(self, s):
        if s <= 0.0:
            return 0.0
        if s >= 1.0:
            return 1.0

        sp_ = self.eps if s < self.eps else s
        sm_ = self.eps if (1.0 - s) < self.eps else (1.0 - s)

        a = exp(-1.0 / sp_)
        b = exp(-1.0 / sm_)
        den = a + b

        return a / den if den > 0.0 else s

    @classmethod
    def _calc_shape_max(cls, nmax, search_eps=1e-4, grid=20001, safety=1.02):
        key = (nmax, float(search_eps), int(grid), float(safety))
        if key in cls._shape_cache:
            return cls._shape_cache[key].copy()

        s = sp.symbols("s", real=True)

        # Equivalent to:
        # exp(-1/s) / (exp(-1/s) + exp(-1/(1-s)))
        #
        # This compact form is usually better for SymPy.
        S = sp.S.One / (sp.S.One + sp.E**(1 - 2 * s) / (s * (1 - s)))

        funcs = []
        expr = S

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

            # Candidate local maxima from grid.
            mid = y[1:-1]
            loc = np.where((mid >= y[:-2]) & (mid >= y[2:]))[0] + 1

            # Always include global grid maximum.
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

                if res.success:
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


if __name__ == "__main__":
    from scipy.signal import lfilter
    import matplotlib.pyplot as plt

    traj = SingleAxisBumpTrajectoryGenerator(
        pos_min=0.0,
        pos_max=100.0,
        init_pos=2.0,
        limits=[
            100.0,    # velocity limit
            1000.0,   # acceleration limit
            10000.0,  # jerk limit
        ],
    )

    traj.update_target(100.0)
    traj.update_target(10.0)
    traj.update_target(60.0)

    dt = 0.001
    pos = []

    for i in range(50000):
        p = traj.get_position(dt)
        pos.append(p)

        if i % 1000 == 0:
            print(f"{i:06d}  p = {p:.6f}  state = {traj.state()}")

        if not traj.is_busy():
            break

    pos = np.asarray(pos, dtype=float)
    t = np.arange(len(pos)) * dt
    limits = traj.limits

    # 5-point backward finite-difference filters.
    b_vel = np.array([25, -48, 36, -16, 3], dtype=float) / (12.0 * dt)
    b_acc = np.array([35, -104, 114, -56, 11], dtype=float) / (12.0 * dt**2)
    b_jerk = np.array([5, -18, 24, -14, 3], dtype=float) / (2.0 * dt**3)

    vel = lfilter(b_vel, [1.0], pos)
    acc = lfilter(b_acc, [1.0], pos)
    jerk = lfilter(b_jerk, [1.0], pos)

    # Ignore startup filter transient.
    trim = 20
    tt = t[trim:]

    vel_check = vel[trim:]
    acc_check = acc[trim:]
    jerk_check = jerk[trim:]

    vmax = float(np.max(np.abs(vel_check)))
    amax = float(np.max(np.abs(acc_check)))
    jmax = float(np.max(np.abs(jerk_check)))

    print("\nDerivative limit check:")
    print(f"  velocity max     = {vmax:.6f}   limit = {limits[0]:.6f}   pass = {vmax <= limits[0]}")
    print(f"  acceleration max = {amax:.6f}   limit = {limits[1]:.6f}   pass = {amax <= limits[1]}")
    print(f"  jerk max         = {jmax:.6f}   limit = {limits[2]:.6f}   pass = {jmax <= limits[2]}")

    print("\nMove finished:")
    print(f"  final position = {pos[-1]:.6f}")
    print(f"  samples        = {len(pos)}")
    print(f"  duration       = {len(pos) * dt:.6f} s")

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
    plt.title("Velocity Check")
    plt.grid(True)

    plt.figure()
    plt.plot(tt, acc_check)
    plt.axhline(limits[1], linestyle="--")
    plt.axhline(-limits[1], linestyle="--")
    plt.xlabel("time [s]")
    plt.ylabel("acceleration")
    plt.title("Acceleration Check")
    plt.grid(True)

    plt.figure()
    plt.plot(tt, jerk_check)
    plt.axhline(limits[2], linestyle="--")
    plt.axhline(-limits[2], linestyle="--")
    plt.xlabel("time [s]")
    plt.ylabel("jerk")
    plt.title("Jerk Check")
    plt.grid(True)

    plt.show()