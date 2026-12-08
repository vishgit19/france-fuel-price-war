"""Why the placebo in did.py fails, and what is left of the spillover after accounting for it.

POST HOC: written after did.py showed large placebo "effects" on 1 Aug 2022.

Hypothesis: rivals near the discounting network follow cost changes faster than remote rivals. Any swing in
diesel costs then opens a temporary near-far price gap that looks like a spillover.

Step 1  Daily near-far gap: coefficients of near x day with the main fixed effects (brand x day, density x day,
        station), for each distance band against > 10 km.
Step 2  Regress the gap on recent national cost movements and on "discount on" indicators:
          gap_t = a + b1 (c_t - mean c[t-7..t-1]) + b2 (c_t - mean c[t-14..t-8]) + b3 (c_t - mean c[t-28..t-15])
                + d_spring * 1[25 Apr-15 May] + d_sep * 1[8-26 Sep] + e_t
        c_t is the mean diesel pump price at supermarkets. It includes the state discount, which reached
        retailers as a cost cut. Newey-West standard errors, 14 lags.
        Transition days are left out: 16-22 May and 1-7 Sep.
Step 3  Placebo distribution: move a 19-day window through 23 May-31 Aug and re-estimate, with and without
        cost controls. Windows overlap, so this shows the size of false effects rather than an exact p-value.

Outputs: results/passthrough.csv, results/daily_gap.csv, results/passthrough_summary.json, figures/passthrough.png
"""
import json
import pathlib
import sys

import matplotlib
import numpy as np
import pandas as pd
import pyfixest as pf
import statsmodels.api as sm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from brands import SUPERMARKETS  # noqa: E402
from did import FIG, RES, SPECS, load, stations  # noqa: E402

BANDS = {"0-2": (0, 2), "2-5": (2, 5), "5-10": (5, 10)}
START, END = "2022-04-25", "2022-09-26"
DROP = [("2022-05-16", "2022-05-22"), ("2022-09-01", "2022-09-07")]
SPRING, SEPT, QUIET = ("2022-04-25", "2022-05-15"), ("2022-09-08", "2022-09-26"), ("2022-05-23", "2022-08-31")
COST = ["cost_1_7", "cost_8_14", "cost_15_28"]


def daily_gap(p, lo, hi):
    """Near-far gap per day, relative to 15 Jul 2022 (the level is arbitrary because of station effects)."""
    w = p[p.day.between(START, END) & (p.km.between(lo, hi, inclusive="left") | (p.km >= 10))].copy()
    w["near"] = (w.km < hi).astype(float)
    ref = (pd.Timestamp("2022-07-15") - pd.Timestamp("2022-01-01")).days
    m = pf.feols(f"price_ct ~ i(day_id, near, ref={ref}) | {SPECS['main']}", data=w, vcov="iid")
    b = m.coef()
    g = pd.Series(b.to_numpy(), index=b.index.str.extract(r"(\d+)")[0].astype(int))
    g.loc[ref] = 0.0
    g.index = pd.Timestamp("2022-01-01") + pd.to_timedelta(g.index, unit="D")
    return g.sort_index()


def cost_controls(p):
    c = p[p.brand_group.isin(SUPERMARKETS)].groupby("day").price_ct.mean().asfreq("D")
    lagged = lambda a, b: c.shift(a).rolling(b - a + 1).mean()  # noqa: E731  mean of c[t-b .. t-a]
    return pd.DataFrame({"cost": c, "cost_1_7": c - lagged(1, 7), "cost_8_14": c - lagged(8, 14), "cost_15_28": c - lagged(15, 28)})


def inside(idx, span):
    return ((idx >= span[0]) & (idx <= span[1])).astype(float)


def fit(d, dummies, controls):
    X = sm.add_constant(d[dummies + (COST if controls else [])])
    return sm.OLS(d.gap, X).fit(cov_type="HAC", cov_kwds={"maxlags": 14})


def placebos(d, controls, length=19):
    q = d[(d.index >= QUIET[0]) & (d.index <= QUIET[1])].copy()
    out = []
    for s in q.index[:-length + 1]:
        q["fake"] = inside(q.index, (s, s + pd.Timedelta(days=length - 1)))
        out.append(fit(q, ["fake"], controls).params["fake"])
    return np.array(out)


def main():
    p = load("Gazole", stations())
    p = p[p.own_group == "other_brand"]
    cc = cost_controls(p)
    rows, series, summary = [], {}, {}
    for band, (lo, hi) in BANDS.items():
        d = daily_gap(p, lo, hi).to_frame("gap").join(cc)
        series[band] = d.gap
        for span in DROP:
            d = d[~((d.index >= span[0]) & (d.index <= span[1]))]
        d["spring"], d["sept"] = inside(d.index, SPRING), inside(d.index, SEPT)
        quiet = d[(d.index >= QUIET[0]) & (d.index <= QUIET[1])]
        r2 = fit(quiet, [], True).rsquared
        for controls in (False, True):
            m, pl = fit(d, ["spring", "sept"], controls), placebos(d, controls)
            ci = m.conf_int()
            for k in ("spring", "sept"):
                rows.append({"band_km": band, "cost_controls": controls, "discount": k, "ct_per_l": m.params[k], "lo": ci.loc[k, 0],
                             "hi": ci.loc[k, 1], "placebo_rms": np.sqrt((pl ** 2).mean()),
                             "share_placebos_larger": (np.abs(pl) >= abs(m.params[k])).mean()})
        summary[band] = {"r2_of_cost_controls_in_quiet_period": round(float(r2), 3),
                         "coef": {k: round(float(m.params[k]), 3) for k in COST}}
    res = pd.DataFrame(rows)
    res.to_csv(RES / "passthrough.csv", index=False, float_format="%.4f")
    gaps = pd.DataFrame(series).join(cc.cost)
    gaps.to_csv(RES / "daily_gap.csv", float_format="%.4f", index_label="day")
    (RES / "passthrough_summary.json").write_text(json.dumps(summary, indent=1))

    fig, (a, b) = plt.subplots(2, 1, figsize=(8.5, 5.6), sharex=True, height_ratios=[1, 1.3])
    a.plot(gaps.index, gaps.cost, color="#444"); a.set_ylabel("ct/l"); a.set_title("Mean supermarket diesel price")
    b.plot(gaps.index, gaps["0-2"], color="#1f5fa8"); b.axhline(0, color="black", lw=0.5)
    b.set_ylabel("ct/l (15 Jul = 0)"); b.set_title("Rivals within 2 km of a discounter minus rivals > 10 km away")
    for ax in (a, b):
        ax.axvspan(pd.Timestamp(SPRING[0]), pd.Timestamp("2022-05-16"), color="#d1701f", alpha=0.15, lw=0)
        ax.axvspan(pd.Timestamp("2022-09-01"), pd.Timestamp(END), color="#d1701f", alpha=0.15, lw=0)
    b.text(0.01, 0.04, "shaded: TotalEnergies discount active", transform=b.transAxes, fontsize=8, color="#8a4a12")
    fig.tight_layout(); fig.savefig(FIG / "passthrough.png", dpi=160); plt.close(fig)
    return res, summary


if __name__ == "__main__":
    res, summary = main()
    print(res.round(2).to_string()); print(json.dumps(summary, indent=1))
