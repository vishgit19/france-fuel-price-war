"""Does the near-zero average spillover hide groups of rivals that did respond? Double/debiased ML.

Unit       rival station (known brand outside the network, road, no Corsica).
Treatment  nearest TotalEnergies/Elan station within 2 km (1) or more than 10 km away (0).
Outcome    change in mean diesel price, 8-26 Sep minus 4 Jul-31 Aug 2022 (ct/l).
Controls   location, density of non-network stations, services, brand group, and the station's own weekly price
           path before the event. The path lets the learners adjust for how fast a station follows costs, the
           confounder found in passthrough.py.
Model      partially linear regression (DoubleML) with random-forest nuisances; folds and standard errors
           clustered by departement; median over 5 sample splits.
Placebo    the same model for 8-26 Aug minus 4-31 Jul, with the price path from 23 May to 3 Jul. If a group's
           placebo is not close to zero, its September estimate should not be read as causal.

Outputs: results/causal_ml.csv, figures/causal_ml.png
"""
import pathlib
import sys
import warnings

import doubleml as dml
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from brands import SUPERMARKETS  # noqa: E402
from did import FIG, RES, load, stations  # noqa: E402

warnings.filterwarnings("ignore")
DESIGNS = {
    "september": {"pre": ("2022-07-04", "2022-08-31"), "post": ("2022-09-08", "2022-09-26"), "path": ("2022-07-04", "2022-08-31")},
    "placebo_aug": {"pre": ("2022-07-04", "2022-07-31"), "post": ("2022-08-08", "2022-08-26"), "path": ("2022-05-23", "2022-07-03")},
}
STATIC = ["lat", "lon", "n_nontotal_2km", "n_nontotal_5km", "n_nontotal_10km", "n_nontotal_20km", "n_services"]


def dataset(p, design):
    cfg = DESIGNS[design]
    mean = lambda span: p[p.day.between(*span)].groupby("station_id").price_ct.mean()  # noqa: E731
    path = p[p.day.between(*cfg["path"])].copy()
    path["wk"] = (path.day - pd.Timestamp(cfg["path"][0])).dt.days // 7
    weekly = path.pivot_table(index="station_id", columns="wk", values="price_ct")
    level = weekly.mean(axis=1)
    weekly = weekly.sub(level, axis=0).add_prefix("path_")
    posts = path[path.stale_days == 0].groupby("station_id").size().rename("n_posts")
    st = p.drop_duplicates("station_id").set_index("station_id")
    d = st[STATIC + ["brand_group", "dept", "km"]].join(weekly).join(level.rename("level")).join(posts)
    d["y"] = mean(cfg["post"]) - mean(cfg["pre"])
    d = d[(d.km < 2) | (d.km >= 10)].dropna()
    d["near"] = (d.km < 2).astype(int)
    d["supermarket"] = d.brand_group.isin(SUPERMARKETS)
    d = pd.concat([d, pd.get_dummies(d.brand_group, prefix="bg", dtype=float)], axis=1)
    x = STATIC + ["level", "n_posts"] + [c for c in d if c.startswith(("path_", "bg_"))]
    d["dept_code"] = pd.factorize(d.dept)[0]
    return d.reset_index(drop=True), x


def estimate(d, x):
    np.random.seed(0)
    data = dml.DoubleMLData(d[["y", "near", "dept_code"] + x].astype(float), "y", "near", x_cols=x, cluster_cols="dept_code")
    rf = dict(n_estimators=300, min_samples_leaf=10, max_features=0.4, n_jobs=-1, random_state=0)
    m = dml.DoubleMLPLR(data, RandomForestRegressor(**rf), RandomForestClassifier(**rf), n_folds=5, n_rep=5).fit()
    ci = m.confint().iloc[0]
    return {"ct_per_l": m.coef[0], "se": m.se[0], "lo": ci.iloc[0], "hi": ci.iloc[1], "n_near": int(d.near.sum()), "n_far": int((1 - d.near).sum())}


def main():
    p = load("Gazole", stations())
    p = p[p.own_group == "other_brand"]
    rows = []
    for design in DESIGNS:
        d, x = dataset(p, design)
        cut = d.n_nontotal_5km.median()
        groups = {"all rivals": d.index == d.index, "supermarkets": d.supermarket, "fuel brands and independents": ~d.supermarket,
                  f"few competitors (≤ {cut:.0f} in 5 km)": d.n_nontotal_5km <= cut, f"many competitors (> {cut:.0f} in 5 km)": d.n_nontotal_5km > cut}
        for g, mask in groups.items():
            rows.append({"design": design, "group": g, **estimate(d[mask].reset_index(drop=True), x)})
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(RES / "causal_ml.csv", index=False, float_format="%.4f")
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for design, color, off, label in (("september", "#1f5fa8", -0.12, "September discount"), ("placebo_aug", "#9aa5b1", 0.12, "placebo (August)")):
        r = res[res.design == design].reset_index(drop=True)
        ax.errorbar(r.ct_per_l, r.index + off, xerr=[r.ct_per_l - r.lo, r.hi - r.ct_per_l], fmt="o", color=color, label=label)
    ax.set_yticks(range(len(r)), res[res.design == "september"].group); ax.invert_yaxis(); ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("ct/l, rivals within 2 km minus rivals > 10 km away (95% intervals)"); ax.set_title("Spillover by type of rival (double ML)")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "causal_ml.png", dpi=160); plt.close(fig)
    return res


if __name__ == "__main__":
    main()
