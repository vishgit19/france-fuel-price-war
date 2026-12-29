"""Where should a small delivery fleet refuel, and which fuel cards should it hold? Mixed-integer program.

Six vans each drive a fixed weekly tour. For every candidate station along a tour the model decides whether to
stop and how many litres to buy. The fleet also chooses at most K fuel-card networks, which links all vans.

  min   sum price_i * x_i  +  stop_cost * y_i  +  detour_cost_i * y_i
  s.t.  tank level between reserve and capacity everywhere; each van ends at its starting level
        x_i <= capacity * y_i                          buy only where you stop
        y_i <= z_network(i),  sum z <= K               stop only where a fuel card is held

Scenarios (19-25 Sep 2022 prices):  actual;  no_discount = TotalEnergies and Elan stations priced 17.5 ct/l
higher (the first-stage estimate in did_summary.json) with rival prices unchanged, as the spillover is near zero.
Comparison: "refuel when low" is a driver who, once below 20 litres, fills up at the next station on the route.

Simplifications: straight-line legs x 1.3 instead of a road network; stations within 4 km of the line; vehicle,
wage and tour data are illustrative, not from a real fleet.

Outputs: results/refuel_milp.csv, figures/refuel_milp.png
"""
import json
import pathlib
import sys

import highspy  # noqa: F401  (solver used by PuLP)
import matplotlib
import numpy as np
import pandas as pd
import pulp

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC, FIG, RES = ROOT / "data" / "processed", ROOT / "figures", ROOT / "results"
WEEK = ("2022-09-19", "2022-09-25")
ROAD, CORRIDOR_KM, SEGMENT_KM = 1.3, 4.0, 20.0
CAP, RESERVE, START, L_PER_KM = 75.0, 10.0, 40.0, 0.10          # litres, litres per km
WAGE, STOP_MIN, DETOUR_KMH = 25.0, 8.0, 40.0                    # EUR/h, minutes per stop, km/h
CITY = {"Paris": (48.857, 2.352), "Lille": (50.629, 3.057), "Reims": (49.258, 4.032), "Rouen": (49.443, 1.099), "Amiens": (49.894, 2.296),
        "Lyon": (45.764, 4.836), "Grenoble": (45.188, 5.725), "Valence": (44.933, 4.892), "Clermont-Ferrand": (45.777, 3.087),
        "Marseille": (43.297, 5.370), "Montpellier": (43.611, 3.877), "Avignon": (43.949, 4.806), "Toulouse": (43.605, 1.444),
        "Bordeaux": (44.838, -0.579), "Agen": (44.203, 0.616), "Limoges": (45.833, 1.261), "Nantes": (47.218, -1.554),
        "Rennes": (48.117, -1.678), "Angers": (47.478, -0.563), "Le Mans": (48.006, 0.199), "Strasbourg": (48.573, 7.752),
        "Nancy": (48.692, 6.184), "Metz": (49.119, 6.176), "Dijon": (47.322, 5.041)}
TOURS = {"North": ["Paris", "Rouen", "Amiens", "Lille", "Reims", "Paris"], "Rhone-Alpes": ["Lyon", "Grenoble", "Valence", "Clermont-Ferrand", "Lyon"],
         "Mediterranean": ["Marseille", "Avignon", "Valence", "Montpellier", "Marseille"], "South-West": ["Toulouse", "Agen", "Bordeaux", "Limoges", "Toulouse"],
         "West": ["Nantes", "Rennes", "Le Mans", "Angers", "Nantes"], "East": ["Strasbourg", "Metz", "Nancy", "Dijon", "Strasbourg"]}
NETWORK = {"total": "TotalEnergies", "elan": "TotalEnergies", "esso_express": "esso"}


def xy(lat, lon):
    return np.asarray(lon) * 111.32 * np.cos(np.radians(46.5)), np.asarray(lat) * 110.57


def candidates(stops, st):
    """Stations near the tour with position along it (km) and detour (km): the cheapest per network and 20 km
    segment for the optimiser, the tour length, and every station for the driver-habit baseline."""
    px, py = xy(st.lat, st.lon)
    rows, pos = [], 0.0
    for a, b in zip(stops, stops[1:]):
        (ax, ay), (bx, by) = xy(*CITY[a]), xy(*CITY[b])
        L = float(np.hypot(bx - ax, by - ay))
        t = ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / L ** 2
        off = np.abs((px - ax) * (by - ay) - (py - ay) * (bx - ax)) / L
        k = (t >= 0) & (t <= 1) & (off <= CORRIDOR_KM)
        rows.append(st[k].assign(pos=pos + t[k] * L * ROAD, detour=2 * off[k] * ROAD))
        pos += L * ROAD
    c = pd.concat(rows, ignore_index=True)
    c["seg"] = (c.pos // SEGMENT_KM).astype(int)
    # Prune on the cost of a typical 40-litre stop, so pruning does not depend on the solution.
    c["typical"] = c.price * 40 + c.detour * detour_cost_per_km(c.price)
    best = c.sort_values("typical").drop_duplicates(["seg", "network"]).sort_values("pos").reset_index(drop=True)
    return best, pos, c.sort_values("pos").reset_index(drop=True)


def detour_cost_per_km(price):
    return L_PER_KM * price + WAGE / DETOUR_KMH


def solve(tours, k_cards, networks=None):
    """tours: {name: (candidates, length_km)}. Detour fuel is paid for in the objective at the station's price."""
    networks = networks or sorted({n for c, _ in tours.values() for n in c.network})
    m = pulp.LpProblem("refuel", pulp.LpMinimize)
    z = {n: m.add_variable(f"z_{i}", cat="Binary") for i, n in enumerate(networks)}
    m += pulp.lpSum(z.values()) <= k_cards
    cost, x, y = [], {}, {}
    for v, (name, (c, length)) in enumerate(tours.items()):
        bought = 0
        for i, r in enumerate(c.itertuples()):
            x[name, i] = m.add_variable(f"x_{v}_{i}", 0, CAP - RESERVE)
            y[name, i] = m.add_variable(f"y_{v}_{i}", cat="Binary")
            on_arrival = START + bought - L_PER_KM * r.pos
            m += on_arrival >= RESERVE
            m += on_arrival + x[name, i] <= CAP
            m += x[name, i] <= (CAP - RESERVE) * y[name, i]
            m += y[name, i] <= z[r.network]
            bought = bought + x[name, i]
            cost.append(r.price * x[name, i] + (WAGE * STOP_MIN / 60 + r.detour * detour_cost_per_km(r.price)) * y[name, i])
        m += START + bought - L_PER_KM * length == START
    m.setObjective(pulp.lpSum(cost))
    result = m.solve(pulp.HiGHS(msg=False, gapRel=1e-4, timeLimit=300))
    if result.status != pulp.LpSolveStatus.Optimal:
        raise RuntimeError(f"solver status: {result.status}")
    buys = [{"tour": name, "i": i, "network": tours[name][0].network[i], "price": tours[name][0].price[i], "litres": x[name, i].value()}
            for (name, i) in x if y[name, i].value() > 0.5 and x[name, i].value() > 1e-6]
    return result.objective, [n for n in z if z[n].value() > 0.5], pd.DataFrame(buys)


def refuel_when_low(tours, low=20.0):
    """Driver habit: once below `low` litres, fill the tank at the next station passed, whatever the price."""
    total = 0.0
    for c, length in tours.values():
        level, pos, bought = START, 0.0, 0.0
        for r in c.itertuples():
            level -= L_PER_KM * (r.pos - pos); pos = r.pos
            need = L_PER_KM * length - bought
            if level <= low and need > 1e-9:
                q = min(CAP - level, need)
                total += r.price * q + WAGE * STOP_MIN / 60 + r.detour * detour_cost_per_km(r.price)
                level += q; bought += q
        need = L_PER_KM * length - bought  # top up at the end so that every policy buys the same litres
        if need > 1e-9:
            r = c.iloc[-1]
            total += r.price * need + WAGE * STOP_MIN / 60 + r.detour * detour_cost_per_km(r.price)
    return total


def station_prices():
    """Mainland stations off the motorway with a known brand, their network and mean diesel price in the study week."""
    f = pd.read_parquet(PROC / "station_features.parquet")
    f = f[~f.corsica & ~f.motorway & ~f.brand_group.isin(["unknown", "truck_or_gas", "independent", "other_fuel_brand", "other_supermarket"])]
    p = pd.read_parquet(PROC / "panel.parquet", filters=[("fuel", "==", "Gazole")])
    p["day"] = pd.to_datetime(p.day)
    price = (p[p.day.between(*WEEK)].groupby("station_id").price_ct.mean() / 100).rename("price")
    st = f.merge(price, on="station_id")
    st["network"] = st.brand_group.replace(NETWORK)
    return st


def main():
    st = station_prices()
    cut = -json.loads((RES / "did_summary.json").read_text())["first_stage"]["Gazole_A_sep_discount_starts"]["ct_per_l"] / 100
    rows = []
    for scenario in ("actual", "no_discount"):
        s = st.assign(price=st.price + (cut if scenario == "no_discount" else 0) * (st.network == "TotalEnergies"))
        found = {t: candidates(stops, s) for t, stops in TOURS.items()}
        tours = {t: (best, length) for t, (best, length, _) in found.items()}
        passed = {t: (every, length) for t, (_, length, every) in found.items()}
        km = sum(length for _, length in tours.values())
        for k in (1, 2, 8):
            obj, _, b = solve(tours, k)
            rows.append({"scenario": scenario, "policy": f"optimised, {k} card{'s' if k > 1 else ''}" if k < 8 else "optimised, any network",
                         "cost_eur": obj, "litres": b.litres.sum(), "stops": len(b), "eur_per_l_paid": (b.price * b.litres).sum() / b.litres.sum(),
                         "share_total": b.litres[b.network == "TotalEnergies"].sum() / b.litres.sum(), "networks_used": " + ".join(sorted(b.network.unique())), "km": km})
        rows.append({"scenario": scenario, "policy": "refuel when low", "cost_eur": refuel_when_low(passed), "litres": km * L_PER_KM, "km": km})
    res = pd.DataFrame(rows)
    res.to_csv(RES / "refuel_milp.csv", index=False, float_format="%.3f")
    w = res.pivot(index="policy", columns="scenario", values="cost_eur").loc[["optimised, any network", "optimised, 2 cards", "optimised, 1 card", "refuel when low"]]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for j, (c, color, label) in enumerate((("actual", "#1f5fa8", "actual prices"), ("no_discount", "#9aa5b1", "without the TotalEnergies discount"))):
        bars = ax.barh(np.arange(4) + j * 0.36, w[c], height=0.34, color=color, label=label)
        ax.bar_label(bars, fmt="€%.0f", padding=3, fontsize=8)
    ax.set_yticks(np.arange(4) + 0.18, w.index); ax.invert_yaxis(); ax.set_xlabel("weekly fleet cost: fuel, stops and detours (EUR)")
    ax.set_xlim(0, w.max().max() * 1.12); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "refuel_milp.png", dpi=160); plt.close(fig)
    return res


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(main().round(3).to_string())
