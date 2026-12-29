"""The refuelling problem of refuel_milp.py for large fleets, solved exactly without one big integer program.

refuel_milp.py puts every van in a single model, linked only by the choice of fuel cards. That stalls beyond a few
dozen vans. This module uses two facts:

1. Once the set of cards is fixed, the vans are independent. With 7 networks there are at most 127 card sets, so all
   of them are priced and the cheapest allowed set is chosen. No set is skipped, so the choice is exact.

2. One van is a single-item lot-sizing problem. Let B_i be the litres bought up to and including station i. The tank
   limits say  lo_i <= B_i <= hi_i,  where
       lo_i = use up to station i+1 + reserve - start      (enough to reach the next station)
       hi_i = use up to station i   + capacity - start     (the tank cannot overflow)
   B is a staircase. If a flat part of it touches no limit, it can be shifted up or down at a constant rate of cost
   until it touches one or merges with a neighbour, without raising the cost. So some optimal plan only uses levels
   from {0, total} and the lo_i and hi_i, and a dynamic program over these levels is exact:
       f_i(v) = min( f_{i-1}(v),  min over u < v of f_{i-1}(u) + price_i (v - u) + stop_i )
   The inner minimum is a running minimum, so a van with n stations costs O(n^2) for each card set.

The speed also removes the need to keep only the cheapest station per network and 20 km, as refuel_milp.py does.

Tours are drawn at random between 24 French cities and vehicle data are illustrative. Prices and stations are real.

Outputs: results/refuel_fleet.csv
"""
import itertools
import time

import numpy as np
import pandas as pd

from refuel_milp import CAP, CITY, L_PER_KM, RES, RESERVE, ROAD, STOP_MIN, START, WAGE, candidates, detour_cost_per_km, refuel_when_low, station_prices, xy

EPS = 1e-9
FLEETS, SEED = (6, 50, 200, 1000), 2022


def levels(pos, length):
    """Limits lo, hi on the litres bought after each station, and the levels an optimal plan can use."""
    use, total = L_PER_KM * np.asarray(pos, float), L_PER_KM * length
    lo = np.maximum(np.append(use[1:], total) + RESERVE - START, 0.0)
    hi = np.minimum(use + CAP - START, total)
    lo[-1] = total                                   # end the week with the starting level
    v = np.concatenate([[0.0, total], lo, hi])
    return lo, hi, np.unique(v[(v >= 0) & (v <= total + EPS)]), total


def van_costs(c, length, allowed):
    """Least cost of one tour for many card sets at once. allowed: (sets, stations) booleans. Infeasible = inf."""
    return _forward(c, length, allowed)[0][-1][:, -1]


def _forward(c, length, allowed):
    price, stop = c.price.to_numpy(float), WAGE * STOP_MIN / 60 + c.detour.to_numpy(float) * detour_cost_per_km(c.price.to_numpy(float))
    lo, hi, v, _ = levels(c.pos, length)
    f = np.full((len(allowed), len(v)), np.inf)
    if L_PER_KM * c.pos.iloc[0] <= START - RESERVE + EPS:
        f[:, 0] = 0.0
    steps = [f]
    for i in range(len(price)):
        best = np.minimum.accumulate(f - price[i] * v, axis=1)
        buy = np.full_like(f, np.inf)
        buy[:, 1:] = best[:, :-1] + price[i] * v[1:] + stop[i]
        f = np.where(allowed[:, i:i + 1], np.minimum(f, buy), f)
        f[:, (v < lo[i] - EPS) | (v > hi[i] + EPS)] = np.inf
        steps.append(f)
    return steps, v, price, stop


def van_plan(c, length, allowed):
    """Cost and purchases [(station row, litres)] of one tour for one card set, by walking the program backwards."""
    steps, v, price, stop = _forward(c, length, np.asarray(allowed)[None, :])
    j, plan = len(v) - 1, []
    if not np.isfinite(steps[-1][0, j]):
        return np.inf, []
    for i in range(len(price) - 1, -1, -1):
        now, before = steps[i + 1][0, j], steps[i][0]
        if before[j] <= now + EPS:
            continue
        cost = before[:j] + price[i] * (v[j] - v[:j]) + stop[i]
        k = int(np.argmin(cost))
        plan.append((i, v[j] - v[k])); j = k
    return steps[-1][0, -1], plan[::-1]


def solve_fleet(tours, k_cards, networks=None):
    """Same problem and arguments as refuel_milp.solve: returns cost, cards and purchases, optimal for the stations given."""
    networks = networks or sorted({n for c, _ in tours.values() for n in c.network})
    k = min(k_cards, len(networks))
    sets = list(itertools.combinations(range(len(networks)), k))     # an extra card never costs more
    member = np.zeros((len(sets), len(networks)), bool)
    for r, s in enumerate(sets):
        member[r, list(s)] = True
    code = {n: i for i, n in enumerate(networks)}
    total = np.zeros(len(sets))
    for c, length in tours.values():
        total += van_costs(c, length, member[:, c.network.map(code).to_numpy()])
    best = int(np.argmin(total))
    if not np.isfinite(total[best]):
        raise RuntimeError("no card set lets every van finish its tour")
    buys = []
    for name, (c, length) in tours.items():
        _, plan = van_plan(c, length, member[best][c.network.map(code).to_numpy()])
        buys += [{"tour": name, "i": i, "network": c.network.iloc[i], "price": c.price.iloc[i], "litres": q} for i, q in plan]
    return total[best], [networks[i] for i in sets[best]], pd.DataFrame(buys)


def random_tours(n, seed=SEED):
    """n round trips of 400 to 1,500 km through 3 to 5 cities."""
    rng, names, out = np.random.default_rng(seed), list(CITY), {}
    while len(out) < n:
        stops = list(rng.choice(names, rng.integers(3, 6), replace=False))
        stops.append(stops[0])
        p = np.array([xy(*CITY[s]) for s in stops], float)
        if 400 <= np.hypot(*np.diff(p, axis=0).T).sum() * ROAD <= 1500:
            out[f"van {len(out) + 1}"] = stops
    return out


def main():
    st, rows = station_prices(), []
    for n in FLEETS:
        t0 = time.perf_counter()
        found = {t: candidates(stops, st) for t, stops in random_tours(n).items()}
        prep, km = time.perf_counter() - t0, sum(length for _, length, _ in found.values())
        habit = refuel_when_low({t: (every, length) for t, (_, length, every) in found.items()})
        for stations, pick in (("cheapest per 20 km", 0), ("all", 2)):
            tours = {t: (f[pick], f[1]) for t, f in found.items()}
            for k in (1, 2, 7):
                t0 = time.perf_counter()
                try:
                    cost, cards, b = solve_fleet(tours, k)
                except RuntimeError:                 # no single network may cover every tour of a large fleet
                    cost, cards, b = np.nan, ["none feasible"], []
                rows.append({"vans": n, "stations": stations, "cards_allowed": k, "candidate_stops": sum(len(c) for c, _ in tours.values()), "km": km, "cost_eur": cost,
                             "refuel_when_low_eur": habit, "saving": 1 - cost / habit, "stops": len(b), "cards": " + ".join(cards), "prepare_s": prep, "solve_s": time.perf_counter() - t0})
    res = pd.DataFrame(rows)
    res.to_csv(RES / "refuel_fleet.csv", index=False, float_format="%.3f")
    return res


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(main().round(3).to_string())
