"""Event aggregation and label-free synaptic learning."""
from dataclasses import dataclass
import numpy as np

BRANCHES = ("stdp", "matched", "shuffled", "random")
EPS = 1e-12


@dataclass(frozen=True)
class Config:
    rows: int
    cols: int
    polarities: int
    bins: int
    width: float
    steps: int = 16
    neurons: int = 64
    seed: int = 7
    drop: float = 0.12
    column_norm: float = 1.0
    current: float = 0.12
    gain_min: float = 0.01
    gain_max: float = 8.0
    leak: float = 0.88
    target_rate: float = 0.12
    theta_rate: float = 0.05
    theta_min: float = 0.1
    theta_max: float = 6.0
    theta_initial: float = 1.0
    pre: float = 0.8
    post: float = 0.85
    fast: float = 0.55
    slow: float = 0.95
    mix: float = 0.4
    trace_limit: float = 5.0
    beta_min: float = -0.5
    beta_max: float = 2.0
    rho_mean: float = 0.95
    rho_var: float = 0.99
    limit: float = 3.0
    learning_rate: float = 0.02

    @property
    def dimension(self):
        return self.rows * self.cols * self.polarities * self.bins

    def __post_init__(self):
        sizes = (
            self.rows,
            self.cols,
            self.polarities,
            self.bins,
            self.steps,
            self.neurons,
        )
        if any(type(k) is not int or k < 1 for k in sizes) or self.seed < 0:
            raise ValueError("Invalid sensor or network dimensions")
        if not all(np.isfinite(v) for v in vars(self).values()):
            raise ValueError("Nonfinite configuration")
        if not all(0 <= v < 1 for v in (self.rho_mean, self.rho_var, self.drop)):
            raise ValueError("Invalid decay or drop rate")
        if not all(
            0 <= v <= 1
            for v in (
                self.mix,
                self.leak,
                self.fast,
                self.slow,
                self.pre,
                self.post,
                self.target_rate,
            )
        ):
            raise ValueError("Invalid trace or membrane setting")
        if not (
            0 < self.theta_min <= self.theta_initial <= self.theta_max
            and 0 <= self.gain_min <= self.gain_max
            and self.beta_min < self.beta_max
            and self.fast <= self.slow
        ):
            raise ValueError("Invalid parameter bounds")
        if (
            min(
                self.width,
                self.column_norm,
                self.trace_limit,
                self.limit,
                self.learning_rate,
                self.current,
                self.theta_rate,
            )
            <= 0
        ):
            raise ValueError("Expected positive scales")


def aggregate(events, c):
    """Rows contain row, column, time from window start, polarity index."""
    if events.ndim != 2 or events.shape[1] != 4 or not np.isfinite(events).all():
        raise ValueError("Expected finite events with four columns")
    r, x, t, p = events.T
    for values, size in ((r, c.rows), (x, c.cols), (p, c.polarities)):
        if np.any((values < 0) | (values >= size) | (values != np.floor(values))):
            raise ValueError("Invalid spatial or polarity index")
    if np.any((t < 0) | (t >= c.bins * c.width)):
        raise ValueError("Timestamp outside acquisition window")
    bins = np.searchsorted(np.arange(c.bins + 1) * c.width, t, side="right") - 1
    a = (r.astype(int) * c.cols + x.astype(int)) * c.polarities + p.astype(int)
    return np.bincount(a * c.bins + bins, minlength=c.dimension).astype(np.float32)


def rates(counts, c):
    scale = float(counts.mean()) * c.column_norm
    gain = (
        c.gain_max
        if scale <= EPS
        else np.clip(c.current / scale, c.gain_min, c.gain_max)
    )
    return np.clip(counts * float(gain), 0, 1)


def cosine(a, b):
    return float(a @ b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), EPS)


@dataclass
class Modulator:
    mean: float = 0.0
    moment: float = 0.0
    count: int = 0

    def update(self, u, c):
        delta = u - self.mean
        self.mean += (1 - c.rho_mean) * delta
        self.moment = c.rho_var * self.moment + (1 - c.rho_var) * delta**2
        self.count += 1
        variance = self.moment / (1 - c.rho_var**self.count)
        return float(
            np.clip(delta / np.sqrt(max(variance, EPS**2)), -c.limit, c.limit)
        )


class Pathway:
    def __init__(self, c, name):
        self.c = c
        self.name = name
        self.index = BRANCHES.index(name)
        self.modulator = Modulator()
        self.theta = np.full(c.neurons, c.theta_initial, dtype=np.float32)
        self.weights = self.generator(0, 0).random(
            (c.dimension, c.neurons), dtype=np.float32
        )
        self.weights *= c.column_norm / (np.linalg.norm(self.weights, axis=0) + EPS)

    def generator(self, key, stream):
        return np.random.default_rng([int(key), self.index, stream, self.c.seed])

    def simulate(self, counts, key, stream=1, learn=False):
        c = self.c
        rng = self.generator(key, stream)
        prob = rates(counts, c)
        v = np.zeros_like(self.theta)
        last = np.zeros_like(v)
        total = np.zeros_like(v)
        if learn:
            pre = np.zeros_like(prob)
            post = np.zeros_like(v)
            fast = np.zeros_like(self.weights)
            slow = np.zeros_like(self.weights)
        for _ in range(c.steps):
            spikes = (rng.random(c.dimension, dtype=np.float32) < prob).astype(
                np.float32
            )
            v = c.leak * v + spikes @ self.weights - self.theta * last
            last = (v >= self.theta).astype(np.float32)
            total += last
            if learn:
                pre = c.pre * pre + spikes
                post = c.post * post + last
                pair = np.outer(pre, last) - np.outer(spikes, post)
                fast *= c.fast
                fast += pair
                slow *= c.slow
                slow += pair
        if not learn:
            return total / c.steps
        trace = c.mix * fast + (1 - c.mix) * slow
        trace *= min(1.0, c.trace_limit / (np.linalg.norm(trace) + EPS))
        return total / c.steps, trace

    def train(self, events, keys, frames):
        c = self.c
        if len(events) < 3:
            raise ValueError("Three distinct samples required for shuffled views")
        order = self.generator(0, 2).permutation(len(keys))
        for pos, i in enumerate(order):
            key = keys[i]
            z, trace = self.simulate(frames[i], key, 3, True)
            if self.name == "stdp":
                factor = 1.0
            else:
                rng = self.generator(key, 4)
                if self.name == "random":
                    raw = rng.uniform(c.beta_min, c.beta_max)
                else:
                    source = (
                        i if self.name == "matched" else order[(pos + 1) % len(order)]
                    )
                    negative = order[pos - 1]
                    view = events[source]
                    drop = rng.integers(0, int(len(view) * c.drop) + 1)
                    if drop:
                        view = np.delete(
                            view, rng.choice(len(view), drop, replace=False), axis=0
                        )
                    plus = self.simulate(aggregate(view, c), key, 5)
                    minus = self.simulate(frames[negative], key, 6)
                    margin = cosine(z, plus) - cosine(z, minus)
                    raw = c.beta_min + (c.beta_max - c.beta_min) * np.clip(
                        0.5 + 0.5 * margin, 0, 1
                    )
                factor = self.modulator.update(raw, c)
            if z.max() > 0:
                j = int(z.argmax())
                w = self.weights[:, j]
                w += c.learning_rate * factor * trace[:, j]
                np.clip(w, 0, c.column_norm, out=w)
                w *= c.column_norm / (np.linalg.norm(w) + EPS)
            self.theta = np.clip(
                self.theta + c.theta_rate * (z - c.target_rate),
                c.theta_min,
                c.theta_max,
            )
        self.theta.setflags(write=False)
        self.weights.setflags(write=False)
