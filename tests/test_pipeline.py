"""Small checks that need no downloaded data. Run: python -m unittest discover tests"""
import itertools
import pathlib
import sys
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import linprog

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import refuel_fleet as rf  # noqa: E402
import refuel_milp as rm  # noqa: E402
from brands import brand_group  # noqa: E402
from build_panel import MAX_STALE_DAYS, build  # noqa: E402
from robustness import split_signs  # noqa: E402

T = pd.Timestamp


class Brands(unittest.TestCase):
    def test_groups(self):
        for args, want in {("Total Contact",): "total", ("TotalÉnergies Access",): "total", ("Élan",): "elan", ("E. Leclerc",): "leclerc",
                           ("U",): "systeme_u", ("Esso Express",): "esso_express", ("AS 24",): "truck_or_gas", ("Garage Martin",): "independent",
                           (None, None, "Groupement des Mousquetaires"): "intermarche", (float("nan"), "Station Service"): "unknown"}.items():
            self.assertEqual(brand_group(*args), want, args)


class Panel(unittest.TestCase):
    def setUp(self):
        self.prices = pd.DataFrame({"station_id": 1, "fuel": "Gazole", "price": [1.50, 1.60, 1.70, 9.99],
                                    "ts": [T("2022-03-01 08:00"), T("2022-03-01 18:00"), T("2022-03-04 09:00"), T("2022-03-05 09:00")]})
        self.none = pd.DataFrame({"station_id": pd.Series(dtype="int64"), "fuel": pd.Series(dtype=str),
                                  "start_ts": pd.Series(dtype="datetime64[us]"), "end_ts": pd.Series(dtype="datetime64[us]")})

    def series(self, outages):
        p = build(self.prices, outages)
        return p.assign(day=pd.to_datetime(p.day)).set_index("day").price_ct.round(1)

    def test_last_price_carry_forward_and_staleness(self):
        s = self.series(self.none)
        self.assertEqual([s[T(f"2022-03-0{d}")] for d in (1, 2, 3, 4, 5)], [160, 160, 160, 170, 170])  # 9.99 is implausible, so ignored
        self.assertEqual(s.index.max(), T("2022-03-04") + pd.Timedelta(days=MAX_STALE_DAYS))

    def test_stockouts(self):
        def outage(start, end):
            return pd.DataFrame({"station_id": [1], "fuel": ["Gazole"], "start_ts": pd.Series([T(start)]).astype("datetime64[us]"),
                                 "end_ts": pd.Series([pd.to_datetime(end)]).astype("datetime64[us]")})
        s = self.series(outage("2022-03-02 07:00", "2022-03-03 08:00"))
        self.assertNotIn(T("2022-03-02"), s.index)
        self.assertIn(T("2022-03-03"), s.index)  # over before noon
        self.assertEqual(len(self.series(outage("2018-01-01", None))), len(self.series(self.none)))  # old open-ended flag
        self.assertEqual(self.series(outage("2022-03-04 10:00", None)).index.max(), T("2022-03-03"))


class Robustness(unittest.TestCase):
    def test_rises_and_falls_add_up(self):
        d = pd.DataFrame({"gap": [0.0, 1, 2], "c": [2.0, -3, 0]})
        out, cols = split_signs(d, ["c"])
        self.assertEqual(cols, ["c_up", "c_down"])
        self.assertEqual(out.c_up.tolist(), [2, 0, 0])
        self.assertEqual(out.c_down.tolist(), [0, -3, 0])
        self.assertNotIn("c", out)


class Milp(unittest.TestCase):
    def test_matches_brute_force(self):
        """Enumerate every stop pattern and solve the remaining linear program."""
        c = pd.DataFrame({"pos": [60.0, 250, 420, 610, 800], "detour": [0.0, 4, 1, 6, 2], "price": [1.80, 1.62, 1.75, 1.58, 1.70], "network": list("abacb")})
        length = 900.0
        for k in (1, 2, 3):
            best = float("inf")
            for on in itertools.product([0, 1], repeat=5):
                if len({n for n, o in zip(c.network, on) if o}) > k:
                    continue
                A, b = [], []
                for i in range(5):
                    burn = rm.L_PER_KM * c.pos[i]
                    A.append([-1.0 if j < i else 0.0 for j in range(5)]); b.append(rm.START - burn - rm.RESERVE)
                    A.append([1.0 if j <= i else 0.0 for j in range(5)]); b.append(rm.CAP - rm.START + burn)
                r = linprog(c.price, A, b, [[1.0] * 5], [rm.L_PER_KM * length], [(0, (rm.CAP - rm.RESERVE) * o) for o in on])
                if r.success:
                    fixed = sum(o * (rm.WAGE * rm.STOP_MIN / 60 + d * rm.detour_cost_per_km(p)) for o, d, p in zip(on, c.detour, c.price))
                    best = min(best, r.fun + fixed)
            if best == float("inf"):
                with self.assertRaises(RuntimeError):
                    rm.solve({"t": (c, length)}, k)
            else:
                self.assertAlmostEqual(rm.solve({"t": (c, length)}, k)[0], best, delta=0.02)



class Fleet(unittest.TestCase):
    """The decomposed solver must give the optimum of the single integer program, and plans that can be driven."""

    def tours(self, rng):
        out = {}
        for van in ("a", "b"):
            n, length = int(rng.integers(3, 9)), float(rng.uniform(300, 1500))
            pos = np.sort(np.append(rng.uniform(0, 250), rng.uniform(0, length, n - 1)))   # first station in reach
            out[van] = (pd.DataFrame({"pos": pos, "detour": rng.uniform(0, 10, n), "price": rng.uniform(1.4, 2.2, n).round(3), "network": rng.choice(list("xyz"), n)}), length)
        return out

    def test_matches_integer_program(self):
        rng, solved = np.random.default_rng(1), 0
        for _ in range(40):
            tours, k = self.tours(rng), int(rng.integers(1, 4))
            try:
                expected = rm.solve(tours, k)[0]
            except RuntimeError:
                with self.assertRaises(RuntimeError):
                    rf.solve_fleet(tours, k)
                continue
            cost, cards, buys = rf.solve_fleet(tours, k)
            self.assertAlmostEqual(cost, expected, delta=2e-4 * expected)
            self.drive(tours, k, cost, cards, buys)
            solved += 1
        self.assertGreater(solved, 10)

    def drive(self, tours, k, cost, cards, buys):
        """Follow the plan kilometre by kilometre and add up the bill."""
        bill = 0.0
        self.assertLessEqual(len(cards), k)
        for van, (c, length) in tours.items():
            tank, at = rm.START, 0.0
            for b in buys[buys.tour == van].itertuples():
                s = c.iloc[b.i]
                tank -= rm.L_PER_KM * (s.pos - at); at = s.pos
                self.assertGreaterEqual(tank, rm.RESERVE - 1e-6)
                tank += b.litres
                self.assertLessEqual(tank, rm.CAP + 1e-6)
                self.assertIn(s.network, cards)
                bill += s.price * b.litres + rm.WAGE * rm.STOP_MIN / 60 + s.detour * rm.detour_cost_per_km(s.price)
            tank -= rm.L_PER_KM * (length - at)
            self.assertAlmostEqual(tank, rm.START, places=6)
        self.assertAlmostEqual(bill, cost, places=6)


if __name__ == "__main__":
    unittest.main()
