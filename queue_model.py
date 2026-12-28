"""Shares, duration limit and closed queue simulation of haul trucks.

Reproduces Sections 3.1-3.5, Tables 1-3 and Figure 2 of the paper "Comparing
Haul Truck Queueing Time in Telematics Reports and Field Time Studies at an
Open Pit Mine".

Usage : python queue_model.py > results_queue_model.txt
Needs : Python 3.10+, NumPy, SciPy
"""
import heapq
import json
from concurrent.futures import ProcessPoolExecutor
from math import hypot, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import gamma, t as student

SEED = 2026
IN = json.loads((Path(__file__).resolve().parent / "inputs.json").read_text(encoding="utf-8"))
WORK = ("empty travel", "spotting", "loading", "loaded travel", "dump manoeuvre", "dumping")
C12 = IN["cycle_min"]["all 12 studies"]
SHIFT = IN["shift_min"]

LOAD = C12["spotting"] + C12["loading"]                       # 4.52 min at the shovel
TO_DUMP = C12["loaded travel"] + C12["dump manoeuvre"] + C12["dumping"]   # 8.59 min
BACK = C12["empty travel"]                                    # 4.66 min
TRAVEL = TO_DUMP + BACK                                       # 13.25 min
CYCLE = LOAD + TRAVEL                                         # 17.77 min without waiting
LEVELS = list(IN["trucks_per_shovel_by_level"].values())
ALLOCATION = [k for level in LEVELS for k in level]

# coefficient of variation of loading and of travel
SPREAD = {"none": (0.0, 0.0), "low": (0.1, 0.1), "medium": (0.3, 0.2), "high": (0.5, 0.3)}

WARM_CYCLES, CYCLES, REPS_SINGLE = 3000, 60_000, 5
HOURS, WARM_HOURS, REPS_FLEET = 720, 12, 20                   # 60 shifts of 12 h, first one discarded


def draw(rng, mean, cv, size=None):
    if cv == 0:
        return mean if size is None else np.full(size, mean)
    return rng.gamma(1 / cv**2, mean * cv**2, size)


# ---------------------------------------------------------------- shares
def shares():
    print("== Sections 3.1 and 3.2")
    rep, stu = IN["report_share_pct"], IN["time_study_share_pct"]
    print(f"report rows {sum(rep.values()):.1f}%, time study rows {sum(stu.values()):.1f}% "
          f"of {IN['time_study_total_stops_pct']}%")
    q_rep = rep["waiting for loading"]
    q12 = C12["queue share pct"]
    q7 = IN["cycle_min"]["subset of 7 studies"]["queue share pct"]
    q5 = (12 * q12 - 7 * q7) / 5
    for name, q in (("subset of 7", q7), ("all 12", q12), ("remaining 5", q5)):
        print(f"queue share, {name}: {q:.2f}%, gap {q - q_rep:.2f} points, relative {100 * (1 - q_rep / q):.1f}%")
    for name, c in IN["cycle_min"].items():
        work = sum(c[k] for k in WORK)
        cycle = work / (c["net working time pct"] / 100)
        wait = c["queue share pct"] / 100 * cycle
        print(f"{name}: work {work:.2f} min, cycle {cycle:.2f} min, queue per cycle {wait:.2f} min, "
              f"events per cycle {wait / c['queue at shovel']:.2f}, cycles per shift {SHIFT / cycle:.1f}")
    hours = IN["fleet_truck_hours_jan_aug"] * (q12 - q_rep) / 100
    print(f"equivalent of the gap: {hours:.0f} truck-hours, "
          f"{hours / (IN['days_jan_aug'] * 24):.2f} trucks at 24 h per day")


# ---------------------------------------------------------------- duration limit
def time_share(tau, mean, cv):
    """R(tau): share of queue time in events of tau minutes and more, equation (3)."""
    a = 1 / cv**2
    return gamma.sf(tau, a + 1, scale=mean * cv**2)


def event_share(tau, mean, cv):
    return gamma.sf(tau, 1 / cv**2, scale=mean * cv**2)


def duration_limit():
    print("\n== Section 3.3 and Figure 2, points of shift time")
    q, rep = C12["queue share pct"], IN["report_share_pct"]["waiting for loading"]
    gap = q - rep
    d = C12["queue at shovel"]
    cycle = CYCLE / (C12["net working time pct"] / 100)
    d_all = q / 100 * cycle
    p, long = 0.03, 20.0
    short = (d - p * long) / (1 - p)
    cv = sqrt(p * (long - d)**2 + (1 - p) * (short - d)**2) / d
    cases = (("exponential, d = 4.63", time_share(5, d, 1.0)),
             ("gamma, d = 4.63", time_share(5, d, 0.5)),
             ("gamma, d = 2.90", time_share(5, d_all, 0.5)),
             (f"mixture, d = 4.63, short {short:.2f}, CV {cv:.2f}", p * long / d))
    for name, r5 in cases:
        kept = q * r5
        by_limit = min(q * (1 - r5), gap)
        print(f"{name}: R(5) = {r5:.4f}, would be reported {kept:.2f}, limit accounts for "
              f"{by_limit:.2f} = {100 * by_limit / gap:.0f}% of the gap, unexplained {gap - by_limit:.2f}")
    events = SHIFT / cycle * d_all / d
    for name, c in (("exponential", 1.0), ("gamma", 0.5)):
        per = events * event_share(1, d, c)
        print(f"{name}: R(1) = {time_share(1, d, c):.4f}, events per truck and shift "
              f"from 5 min {events * event_share(5, d, c):.1f}, from 1 min {per:.1f}, "
              f"57 trucks {57 * per:.0f}")
    print(f"position records per shift: 57 x {SHIFT} min x 2 = {57 * SHIFT * 2}")


# ---------------------------------------------------------------- one shovel (Table 2)
def one_shovel(seed, n, cv_load, cv_travel):
    """Closed queue, first come first served. Returns wait, % cycles with queue, % busy."""
    rng = np.random.default_rng(seed)
    total = WARM_CYCLES + CYCLES
    load = draw(rng, LOAD, cv_load, total)
    travel = draw(rng, TRAVEL, cv_travel, total)
    arrivals = [(float(x), i) for i, x in enumerate(rng.uniform(0, 18, n))]
    heapq.heapify(arrivals)
    free = busy = begin = 0.0
    wait = np.empty(total)
    for j in range(total):
        at, truck = heapq.heappop(arrivals)
        start = max(at, free)
        wait[j] = start - at
        free = start + load[j]
        if j == WARM_CYCLES:
            begin = start
        if j >= WARM_CYCLES:
            busy += load[j]
        heapq.heappush(arrivals, (free + travel[j], truck))
    w = wait[WARM_CYCLES:]
    return w.mean(), 100 * (w > 0.25).mean(), 100 * busy / (free - begin)


def table_2(pool):
    print("\n== Table 2: one shovel (wait in min, standard error over replications)")
    for name, (cl, ct) in SPREAD.items():
        mean = {}
        for n in (2, 3, 4, 5, 6):
            runs = [pool.submit(one_shovel, [SEED, k, n], n, cl, ct) for k in range(REPS_SINGLE)]
            x = np.array([r.result() for r in runs])
            mean[n] = x.mean(0)[0]
            se = x[:, 0].std(ddof=1) / sqrt(len(x))
            print(f"{name:6s} trucks {n} MF {n * LOAD / CYCLE:.2f}: wait {mean[n]:.2f} (SE {se:.3f}), "
                  f"cycles with queue {x[:, 1].mean():.0f}%, shovel busy {x[:, 2].mean():.0f}%")
        weight = {n: ALLOCATION.count(n) * n / (CYCLE + mean[n]) for n in (2, 3, 4)}
        w = sum(weight[n] * mean[n] for n in weight) / sum(weight.values())
        print(f"{name:6s} observed allocation, weighted by cycles: {w:.2f} min, "
              f"{100 * w / 2.90:.0f}% of 2.90, difference over 31 cycles {31 * (2.90 - w):.0f} min")


# ---------------------------------------------------------------- whole allocation (Table 3)
def fleet(seed, groups, flexible, cv_load, cv_travel):
    """Event simulation of groups of shovels. Trucks stay within their group.

    fixed    : a truck returns to its own shovel
    flexible : at the dump a truck gets the shovel with the earliest expected
               start of loading = expected end of the current loading
               + LOAD x (trucks waiting + trucks on the way to this shovel);
               ties go to the shovel with the lowest number
    The run ends at HOURS; loads started before WARM_HOURS are not recorded.
    """
    rng = np.random.default_rng(seed)
    end, warm = HOURS * 60, WARM_HOURS * 60
    # the two legs together keep the coefficient of variation of the whole travel
    cv_leg = cv_travel / (hypot(TO_DUMP, BACK) / TRAVEL)
    loads, waited = 0, 0.0
    for group in groups:
        m = len(group)
        queue = [[] for _ in group]
        expected_end = [0.0] * m
        loading = [False] * m
        coming = [0] * m
        events, count = [], 0

        def push(time, kind, shovel):
            nonlocal count
            heapq.heappush(events, (time, count, kind, shovel))
            count += 1

        def start(shovel, now):
            nonlocal loads, waited
            arrived = queue[shovel].pop(0)
            expected_end[shovel] = now + LOAD
            loading[shovel] = True
            if now >= warm:
                waited += now - arrived
                loads += 1
            push(now + draw(rng, LOAD, cv_load), "loaded", shovel)

        for s, k in enumerate(group):
            coming[s] = k
            for _ in range(k):
                push(rng.uniform(0, 18), "arrive", s)
        while events:
            now, _, kind, s = heapq.heappop(events)
            if now > end:
                break
            if kind == "arrive":
                coming[s] -= 1
                queue[s].append(now)
                if not loading[s]:
                    start(s, now)
            elif kind == "loaded":
                loading[s] = False
                push(now + draw(rng, TO_DUMP, cv_leg), "dumped", s)
                if queue[s]:
                    start(s, now)
            else:
                if flexible:
                    ready = [(max(expected_end[x], now) if loading[x] else now)
                             + LOAD * (len(queue[x]) + coming[x]) for x in range(m)]
                    s = int(np.argmin(ready))
                coming[s] += 1
                push(now + draw(rng, BACK, cv_leg), "arrive", s)
    return waited / loads, loads / (end - warm) * SHIFT


def even(group):
    k, rest = divmod(sum(group), len(group))
    return [k + (i < rest) for i in range(len(group))]


def half_width(x):
    """95% confidence half-width of a mean over replications."""
    return student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / sqrt(len(x))


def table_3(pool):
    print(f"\n== Table 3: whole allocation, mean and 95% half-width over {REPS_FLEET} replications")
    rules = {"observed, fixed": ([[k] for k in ALLOCATION], False),
             "even, fixed": ([[k] for k in even(ALLOCATION)], False),
             "flexible within a level": (LEVELS, True),
             "flexible, any level": ([ALLOCATION], True)}
    for name in ("low", "medium", "high"):
        cl, ct = SPREAD[name]
        base = None
        for rule, (groups, flexible) in rules.items():
            runs = [pool.submit(fleet, [SEED, k], groups, flexible, cl, ct) for k in range(REPS_FLEET)]
            x = np.array([r.result() for r in runs])
            base = x if base is None else base
            gain = 100 * (x[:, 1] / base[:, 1] - 1)
            less = base[:, 0] - x[:, 0]
            print(f"{name:6s} {rule:24s} wait {x[:, 0].mean():.3f} +- {half_width(x[:, 0]):.3f}, "
                  f"reduction {less.mean():.2f} +- {half_width(less):.2f}, "
                  f"loads per shift {x[:, 1].mean():.0f}, change {gain.mean():+.1f} +- {half_width(gain):.1f}%")


def example():
    print("\n== Section 3.4: October 2023 example")
    for n in (4, 3):
        print(f"{n} trucks: match factor {n * 4.3 / 13.8:.3f}, wait without variation "
              f"{max(0, n * 4.3 - 13.8):.1f} min per cycle")


if __name__ == "__main__":
    print(f"NumPy {np.__version__}, PCG64, seed {SEED}")
    shares()
    duration_limit()
    with ProcessPoolExecutor() as pool:
        table_2(pool)
        table_3(pool)
    example()
