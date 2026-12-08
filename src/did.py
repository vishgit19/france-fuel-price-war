"""Did rivals near the discounting network (TotalEnergies + Elan) cut prices too?

ANALYSIS PLAN, fixed on 8 Dec 2026 before any spillover estimate was computed
  Rivals      road stations with a known brand outside the network; no motorway, no Corsica.
  Exposure    distance to the nearest network station: 0-1, 1-2, 2-3, 3-5, 5-10 km; reference > 10 km.
  Event A     1 Sep 2022, network cuts 20 ct/l. Pre 4 Jul-31 Aug; post 8-26 Sep. The first week is left out
              because low-turnover stations pass the state discount through later. The window stops before
              the refinery strikes of 27 Sep.
  Event B     mid-May 2022, network's earlier 10 ct/l discount ends; the state discount does not change.
              Pre 25 Apr-15 May; post 23 May-12 Jun. Spillovers predict the OPPOSITE sign to event A.
  Main spec   station FE + brand group x day FE + local density quintile x day FE, diesel,
              standard errors clustered by departement.
  Checks      simpler and stricter fixed effects, E10, a placebo on 1 Aug, official-id links only,
              and no stations with changes beyond +-12 ct/l relative to their brand.

Brand x day effects remove any nationwide response by a chain, so this measures LOCAL spillovers only.

Outputs: results/did.csv, results/event_study.csv, results/did_summary.json, figures/event_study.png,
figures/spillover_by_distance.png
"""
import json
import pathlib
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC, FIG, RES = ROOT / "data" / "processed", ROOT / "figures", ROOT / "results"
EVENTS = {
    "A_sep_discount_starts": (("2022-07-04", "2022-08-31"), ("2022-09-08", "2022-09-26")),
    "B_may_discount_ends": (("2022-04-25", "2022-05-15"), ("2022-05-23", "2022-06-12")),
    "placebo_1_aug": (("2022-07-04", "2022-07-31"), ("2022-08-08", "2022-08-26")),
}
BANDS = {"b0_1": (0, 1), "b1_2": (1, 2), "b2_3": (2, 3), "b3_5": (3, 5), "b5_10": (5, 10)}
SPECS = {
    "simple": "station_id + day_id",
    "main": "station_id + brand_day + dens_day",
    "main_plus_dept_day": "station_id + brand_day + dens_day + dept_day",
}


def stations():
    f = pd.read_parquet(PROC / "station_features.parquet")
    f = f[~f.motorway & ~f.corsica].copy()
    f["dept"] = f.postcode.str[:2]
    f["km"] = f.d_discount_m / 1000
    for b, (lo, hi) in BANDS.items():
        f[b] = ((f.km >= lo) & (f.km < hi)).astype(float)
    f["density_q"] = pd.qcut(f.n_nontotal_10km.rank(method="first"), 5, labels=False)
    return f


def load(fuel, f):
    p = pd.read_parquet(PROC / "panel.parquet", filters=[("fuel", "==", fuel)])
    p["day"] = pd.to_datetime(p.day)
    p["day_id"] = (p.day - pd.Timestamp("2022-01-01")).dt.days
    p = p.merge(f, on="station_id")
    for name, col in (("brand_day", "brand_group"), ("dens_day", "density_q"), ("dept_day", "dept")):
        p[name] = pd.factorize(p[col])[0] * 1000 + p.day_id
    return p


def window(p, event):
    (a, b), (c, d) = EVENTS[event]
    w = p[p.day.between(a, b) | p.day.between(c, d)].copy()
    w["post"] = (w.day >= c).astype(float)
    n = w.groupby("station_id").post.agg(["sum", "count"])  # need both periods
    return w[w.station_id.isin(n.index[(n["sum"] >= 5) & (n["count"] - n["sum"] >= 10)])]


def did(w, fe):
    terms = []
    for b in BANDS:
        w[f"{b}_post"] = w[b] * w.post
        terms.append(f"{b}_post")
    m = pf.feols(f"price_ct ~ {' + '.join(terms)} | {fe}", data=w, vcov={"CRV1": "dept"})
    t = m.tidy().reset_index().rename(columns={"Coefficient": "term", "Estimate": "ct_per_l", "Std. Error": "se",
                                               "Pr(>|t|)": "p", "2.5%": "lo", "97.5%": "hi"})
    t["band_km"] = t.term.str.removesuffix("_post").map(lambda b: "{}-{}".format(*BANDS[b]))
    return t[["band_km", "ct_per_l", "se", "lo", "hi", "p"]].assign(stations=w.station_id.nunique(), obs=len(w))


def event_study(p, fe, start="2022-07-04", end="2022-09-28"):
    """Weekly effect for stations within 2 km, against > 10 km; the last week before 1 Sep is the reference."""
    w = p[p.day.between(start, end) & ((p.km < 2) | (p.km >= 10))].copy()
    # Weeks run Thursday-Wednesday so that 1 Sep 2022 (a Thursday) starts a week.
    w["wk"] = (w.day - pd.Timestamp("2022-09-01")).dt.days // 7
    terms = []
    for k in sorted(w.wk.unique()):
        if k == -1:
            continue
        name = f"w_{'m' if k < 0 else 'p'}{abs(k)}"
        w[name] = ((w.wk == k) & (w.km < 2)).astype(float)
        terms.append((k, name))
    m = pf.feols(f"price_ct ~ {' + '.join(n for _, n in terms)} | {fe}", data=w, vcov={"CRV1": "dept"})
    t = m.tidy()
    out = pd.DataFrame([{"week": int(k), "ct_per_l": t.loc[n, "Estimate"], "lo": t.loc[n, "2.5%"], "hi": t.loc[n, "97.5%"]}
                        for k, n in terms] + [{"week": -1, "ct_per_l": 0.0, "lo": 0.0, "hi": 0.0}]).sort_values("week")
    pre = [n for k, n in terms if k < -1]
    names = list(m._coefnames)
    i = [names.index(n) for n in pre]
    beta, V = m.coef().to_numpy()[i], np.asarray(m._vcov)[np.ix_(i, i)]
    F = beta @ np.linalg.solve(V, beta) / len(i)  # joint test that all pre-period weeks are zero
    return out, float(stats.f.sf(F, len(i), w.dept.nunique() - 1))


def own_cut(p_all, event):
    """First stage: network stations against all rivals, station + day FE."""
    w = window(p_all[p_all.own_group.isin(["total_network", "elan", "other_brand"])], event)
    w["net_post"] = (w.own_group != "other_brand") * w.post
    t = pf.feols("price_ct ~ net_post | station_id + day_id", data=w, vcov={"CRV1": "dept"}).tidy().loc["net_post"]
    return {"ct_per_l": round(t["Estimate"], 2), "se": round(t["Std. Error"], 2)}


def main():
    f = stations()
    rows, summary = [], {"first_stage": {}}
    data = {fuel: load(fuel, f) for fuel in ("Gazole", "E10")}
    for fuel, p_all in data.items():
        p = p_all[p_all.own_group == "other_brand"]
        for ev in EVENTS:
            summary["first_stage"][f"{fuel}_{ev}"] = own_cut(p_all, ev)
            w = window(p, ev)
            for spec, fe in SPECS.items():
                rows.append(did(w, fe).assign(fuel=fuel, event=ev, spec=spec))
            if fuel == "Gazole":
                rows.append(did(w[w.link == "official_id"].copy(), SPECS["main"]).assign(fuel=fuel, event=ev, spec="official_links_only"))
                ch = w.pivot_table(index=["station_id", "brand_group"], columns="post", values="price_ct").pipe(lambda x: x[1.0] - x[0.0])
                rel = ch - ch.groupby("brand_group").transform("median")
                keep = rel[rel.abs() <= 12].index.get_level_values("station_id")
                rows.append(did(w[w.station_id.isin(keep)].copy(), SPECS["main"]).assign(fuel=fuel, event=ev, spec="trimmed_12ct"))
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(RES / "did.csv", index=False, float_format="%.4f")

    p = data["Gazole"][data["Gazole"].own_group == "other_brand"]
    es = []
    for spec in ("simple", "main"):
        e, pv = event_study(p, SPECS[spec])
        es.append(e.assign(spec=spec))
        summary[f"pretrend_joint_p_{spec}"] = round(pv, 4)
    es = pd.concat(es)
    es.to_csv(RES / "event_study.csv", index=False, float_format="%.4f")
    summary["main"] = {ev: res.query("fuel=='Gazole' and event==@ev and spec=='main'").set_index("band_km")[["ct_per_l", "lo", "hi"]]
                       .round(2).to_dict("index") for ev in EVENTS}
    (RES / "did_summary.json").write_text(json.dumps(summary, indent=1))
    plots(res, es)
    return res, es, summary


def plots(res, es):
    fig, ax = plt.subplots(figsize=(8, 4))
    for spec, color, off, label in (("simple", "#9aa5b1", -0.1, "station + day effects"), ("main", "#1f5fa8", 0.1, "main specification")):
        e = es[es.spec == spec]
        ax.errorbar(e.week + off, e.ct_per_l, yerr=[e.ct_per_l - e.lo, e.hi - e.ct_per_l], fmt="o", ms=4, color=color, lw=1.2, label=label)
    ax.axhline(0, color="black", lw=0.6); ax.axvline(-0.5, color="grey", ls="--", lw=1)
    ax.set_xlabel("weeks from 1 Sep 2022"); ax.set_ylabel("ct/l")
    ax.set_title("Rival diesel prices within 2 km of a discounter, relative to > 10 km")
    ax.set_ylim(top=1.4); ax.legend(frameon=False, loc="upper left", ncol=2); fig.tight_layout(); fig.savefig(FIG / "event_study.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    styles = (("A_sep_discount_starts", "#1f5fa8", -0.15, "discount starts (1 Sep)"), ("B_may_discount_ends", "#d1701f", 0, "earlier discount ends (mid-May)"),
              ("placebo_1_aug", "#9aa5b1", 0.15, "placebo (1 Aug)"))
    for ev, color, off, label in styles:
        r = res.query("fuel=='Gazole' and event==@ev and spec=='main'").reset_index(drop=True)
        ax.errorbar(r.index + off, r.ct_per_l, yerr=[r.ct_per_l - r.lo, r.hi - r.ct_per_l], fmt="o", ms=5, color=color, label=label)
    ax.set_xticks(range(len(BANDS)), [f"{lo}–{hi} km" for lo, hi in BANDS.values()])
    ax.axhline(0, color="black", lw=0.6); ax.set_ylabel("ct/l relative to > 10 km")
    ax.set_xlabel("distance to nearest TotalEnergies or Elan station")
    ax.set_title("Rival diesel price change by distance (95% intervals)")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "spillover_by_distance.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    res, es, summary = main()
    pd.set_option("display.width", 200, "display.max_rows", 300)
    print(res.round(3).to_string()); print(es.round(2).to_string()); print(json.dumps(summary, indent=1))
