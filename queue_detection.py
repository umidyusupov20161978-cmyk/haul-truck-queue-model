"""Check of the queue detection algorithm (Algorithm 1) on synthetic positions.

Reproduces Section 4.2 and Table 4 of the paper "Comparing Haul Truck Queueing
Time in Telematics Reports and Field Time Studies at an Open Pit Mine".

The trajectories come from the same closed queue model as in queue_model.py.
The result checks the logic of the algorithm. It is not a field validation.

Usage : python queue_detection.py > results_queue_detection.txt
Needs : Python 3.10+, NumPy
"""
import heapq
from dataclasses import dataclass, replace

import numpy as np

SEED, SHIFTS, SHIFT = 2026, 60, 720.0

# Algorithm 1
ZONE, SPOT = 80.0, 25.0        # radii, m
SPEED = 3.0                    # standing below this speed, km/h
STORE = 0.5                    # shortest stored state, min
LOST = 2.0                     # no fix for this time: UNKNOWN, min
REPORT = 1.0                   # shortest queue in the report, min
TRAVEL, STOP_IN_ZONE, QUEUE, LOADING, UNKNOWN = range(5)

# mean durations, min
SPOTTING, LOAD, ROAD = 0.87, 3.65, 13.25
CV = {"medium": (0.3, 0.2), "high": (0.5, 0.3)}


@dataclass(frozen=True)
class Case:
    name: str
    interval: float = 0.5      # between positions, min
    sd_pos: float = 5.0        # position error, m
    sd_speed: float = 1.0      # speed error, km/h
    lost: float = 0.02         # share of single lost positions
    idle: float = 0.05         # share of cycles with a stop in the zone after loading
    outages: float = 0.0       # mean number of long signal losses per truck and shift
    intruder: float = 0.0      # share of queues in which the next truck waits on the loading spot
    queue_at: float = 45.0     # distance of the queue from the shovel, m
    spread: str = "medium"
    use_unknown: bool = True


def visits(rng, n, case):
    """Truth: (truck, arrival, start of spotting, start of loading, end of loading, exit, waits on spot)."""
    cl, ct = CV[case.spread]

    def g(mean, cv):
        return rng.gamma(1 / cv**2, mean * cv**2)

    queue = [(rng.uniform(0, 18), i) for i in range(n)]
    heapq.heapify(queue)
    free, out = 0.0, []
    while queue:
        arrive, i = heapq.heappop(queue)
        if arrive > SHIFT:
            continue
        spot = max(arrive, free)
        load = spot + g(SPOTTING, cl)
        done = load + g(LOAD, cl)
        leave = done + (g(3, 0.5) if rng.random() < case.idle else 0)
        out.append((i, arrive, spot, load, done, leave, rng.random() < case.intruder))
        free = done
        heapq.heappush(queue, (leave + g(ROAD, ct), i))
    return out


def positions(rng, n, truth, case):
    """Distance to the shovel (m), speed (km/h) and lost flags, truck x time."""
    t = np.arange(rng.uniform(0, case.interval), SHIFT + 40, case.interval)
    dist = np.full((n, len(t)), 999.0)
    speed = np.full((n, len(t)), 20.0)

    def put(i, a, b, d, v):
        m = (t >= a) & (t < b)
        dist[i, m] = d(t[m]) if callable(d) else d
        speed[i, m] = v

    for i, arrive, spot, load, done, leave, on_spot in truth:
        put(i, arrive - 0.25, arrive, 60, 12)
        put(i, arrive, spot, 20 if on_spot else case.queue_at, 0)
        put(i, spot, load, lambda x: 30 - 15 * (x - spot) / (load - spot), 6)
        put(i, load, done, 12, 0)
        put(i, done, leave, 50, 0)
    dist = np.abs(dist + rng.normal(0, case.sd_pos, dist.shape))
    speed = np.abs(speed + rng.normal(0, case.sd_speed, speed.shape))
    lost = rng.random(dist.shape) < case.lost
    for i in range(n):
        for _ in range(rng.poisson(case.outages)):
            a = rng.uniform(0, SHIFT)
            lost[i, (t >= a) & (t < a + rng.uniform(3, 15))] = True
    return t, dist, speed, lost


def classify(t, dist, speed, lost, case):
    """Algorithm 1: state of every truck at every request, last fix is kept until LOST."""
    n, m = dist.shape
    state = np.full((n, m), TRAVEL)
    d, v, last = np.full(n, 999.0), np.full(n, 20.0), np.full(n, -np.inf)
    for k in range(m):
        ok = ~lost[:, k]
        d[ok], v[ok], last[ok] = dist[ok, k], speed[ok, k], t[k]
        known = t[k] - last < LOST if case.use_unknown else np.ones(n, bool)
        on = known & (d < SPOT)
        in_zone = known & (d < ZONE)
        for i in range(n):
            others = on.sum() - on[i]
            if not known[i]:
                s = UNKNOWN
            elif on[i] and others and case.use_unknown:
                s = UNKNOWN
            elif in_zone[i] and v[i] < SPEED:
                s = LOADING if on[i] else QUEUE if others else STOP_IN_ZONE
            else:
                s = TRAVEL
            state[i, k] = s
    return state


def events(t, flag, interval):
    """Runs of a state; gaps up to 30 s or one interval are bridged; runs under STORE dropped."""
    step = np.diff(np.r_[0, flag.astype(int), 0])
    runs = []
    for a, b in zip(np.where(step == 1)[0], np.where(step == -1)[0]):
        begin, end = t[a], t[b - 1] + interval
        if runs and begin - runs[-1][1] <= 0.5 + 1e-9:
            runs[-1][1] = end
        else:
            runs.append([begin, end])
    return [r for r in runs if r[1] - r[0] >= STORE - 1e-9]


def overlap(a, b):
    return min(a[1], b[1]) - max(a[0], b[0])


def matched(event, others):
    """An event is matched if one event of the other list covers more than half of it."""
    return any(overlap(event, o) > 0.5 * (event[1] - event[0]) for o in others)


def run(case, n):
    rng = np.random.default_rng([SEED, n])
    recall, precision, error, true_min, unknown = [], [], [], [], []
    for _ in range(SHIFTS):
        truth = visits(rng, n, case)
        t, dist, speed, lost = positions(rng, n, truth, case)
        state = classify(t, dist, speed, lost, case)
        hit = real = right = found = 0
        for i in range(n):
            true = [(v[1], v[2]) for v in truth if v[0] == i and v[2] > v[1]]
            seen = events(t, state[i] == QUEUE, case.interval)
            error.append(abs(sum(b - a for a, b in true) - sum(b - a for a, b in seen)))
            true_min.append(sum(b - a for a, b in true))
            long_true = [e for e in true if e[1] - e[0] >= REPORT]
            long_seen = [e for e in seen if e[1] - e[0] >= REPORT]
            hit += sum(matched(e, seen) for e in long_true)
            real += len(long_true)
            right += sum(matched(e, true) for e in long_seen)
            found += len(long_seen)
        recall.append(100 * hit / real)
        precision.append(100 * right / found if found else np.nan)
        unknown.append(100 * (state[:, t < SHIFT] == UNKNOWN).mean())
    r, p = np.array(recall), np.array(precision)
    return (r.mean(), r.std(ddof=1), np.nanmean(p), np.nanstd(p, ddof=1),
            np.mean(error), np.mean(true_min), np.mean(unknown))


BASE = Case("base case")
CASES = (
    BASE,
    replace(BASE, name="base case, UNKNOWN switched off", use_unknown=False),
    replace(BASE, name="positions every 10 s", interval=1 / 6),
    replace(BASE, name="positions every 60 s", interval=1.0),
    replace(BASE, name="signal lost for 3-15 min, twice per shift", outages=2.0),
    replace(BASE, name="the same, UNKNOWN switched off", outages=2.0, use_unknown=False),
    replace(BASE, name="next truck waits on the loading spot in 10% of cycles", intruder=0.1),
    replace(BASE, name="the same, UNKNOWN switched off", intruder=0.1, use_unknown=False),
    replace(BASE, name="lost signal and occupied spot together", outages=2.0, intruder=0.1),
    replace(BASE, name="both, UNKNOWN switched off", outages=2.0, intruder=0.1, use_unknown=False),
    replace(BASE, name="position error 10 m", sd_pos=10.0),
    replace(BASE, name="queue at 35 m instead of 45 m", queue_at=35.0),
    replace(BASE, name="high variability of durations", spread="high"),
)

if __name__ == "__main__":
    print(f"NumPy {np.__version__}, PCG64, seed {SEED}, {SHIFTS} shifts per row")
    print("recall and precision: mean and standard deviation over shifts, %, queues of 1 min and more")
    print("error and true queue: min per truck and shift; UNKNOWN: % of truck time")
    for n in (3, 4):
        print(f"\n== {n} trucks")
        for case in CASES:
            r, rs, p, ps, e, q, u = run(case, n)
            print(f"{case.name:55s} recall {r:5.1f} ({rs:4.1f})  precision {p:5.1f} ({ps:4.1f})  "
                  f"error {e:5.1f}  true {q:5.1f}  UNKNOWN {u:4.1f}")
