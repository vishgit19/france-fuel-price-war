"""Does the cost-corrected September estimate in passthrough.py depend on how it was built?

POST HOC: written on 29 Dec 2026, after the main results were known. Every variant is reported.

Each variant repeats the three steps of passthrough.py with one change:
  baseline         as in passthrough.py
  remote_cost      cost index from supermarkets > 10 km from a discounter only, so a local response cannot leak into it
  asymmetric       separate coefficients for cost rises and cost falls (prices often rise faster than they fall)
  fresh_prices     only prices posted in the last 3 days
  official_links   only stations linked to a brand through the official id
  e10              E10 petrol instead of diesel, with an E10 cost index

Outputs: results/robustness.csv
"""
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from did import RES, load, stations  # noqa: E402
from passthrough import COST, DROP, QUIET, SEPT, SPRING, cost_controls, daily_gap, inside  # noqa: E402

BANDS = {"0-2": (0, 2), "2-5": (2, 5)}
VARIANTS = ("baseline", "remote_cost", "asymmetric", "fresh_prices", "official_links", "e10")


def split_signs(d, cols):
    """Replace each cost change by its positive and its negative part."""
    out = d.drop(columns=cols)
    for c in cols:
        out[f"{c}_up"], out[f"{c}_down"] = d[c].clip(lower=0), d[c].clip(upper=0)
    return out, [f"{c}_{s}" for c in cols for s in ("up", "down")]


def fit(d, x):
    return sm.OLS(d.gap, sm.add_constant(d[x])).fit(cov_type="HAC", cov_kwds={"maxlags": 14})


def placebo_errors(d, controls, length=19):
    q = d[(d.index >= QUIET[0]) & (d.index <= QUIET[1])].copy()
    out = []
    for s in q.index[:-length + 1]:
        q["fake"] = inside(q.index, (s, s + pd.Timedelta(days=length - 1)))
        out.append(fit(q, ["fake"] + controls).params["fake"])
    return np.array(out)


def run(variant):
    p = load("E10" if variant == "e10" else "Gazole", stations())
    p = p[p.own_group == "other_brand"]
    cost = cost_controls(p[p.km >= 10] if variant == "remote_cost" else p)
    if variant == "fresh_prices":
        p = p[p.stale_days <= 3]
    if variant == "official_links":
        p = p[p.link == "official_id"]
    rows = []
    for band, (lo, hi) in BANDS.items():
        d = daily_gap(p, lo, hi).to_frame("gap").join(cost)
        for a, b in DROP:
            d = d[~((d.index >= a) & (d.index <= b))]
        d["spring"], d["sept"] = inside(d.index, SPRING), inside(d.index, SEPT)
        d, controls = split_signs(d, COST) if variant == "asymmetric" else (d, list(COST))
        m, pl = fit(d, ["spring", "sept"] + controls), placebo_errors(d, controls)
        lo95, hi95 = m.conf_int().loc["sept"]
        rows.append({"variant": variant, "band_km": band, "ct_per_l": m.params["sept"], "lo": lo95, "hi": hi95,
                     "placebo_rms": np.sqrt((pl ** 2).mean()),
                     "share_placebos_larger": (np.abs(pl) >= abs(m.params["sept"])).mean()})
    return rows


def main():
    with ProcessPoolExecutor(max_workers=3) as pool:
        res = pd.DataFrame([r for rows in pool.map(run, VARIANTS) for r in rows])
    res.to_csv(RES / "robustness.csv", index=False, float_format="%.4f")
    return res


if __name__ == "__main__":
    print(main().round(2).to_string())
