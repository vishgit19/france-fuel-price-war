"""Corsica, descriptive only: price changes by brand around the three TotalEnergies discount dates.

Change in mean diesel price relative to the median change at mainland supermarkets (ct/l). Corsica is an island
market with no supermarket fuel and its own tax rules, and has no unexposed control group, so it is not in did.py.

Output: results/corsica.csv
"""
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from brands import SUPERMARKETS, norm  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
WINDOWS = {"1 Sep, 20 ct discount starts": (("2022-08-01", "2022-08-31"), ("2022-09-08", "2022-09-26")),
           "mid-May, 10 ct discount ends": (("2022-05-05", "2022-05-14"), ("2022-05-18", "2022-05-27")),
           "mid-Nov, 20 ct becomes 10 ct": (("2022-11-03", "2022-11-13"), ("2022-11-18", "2022-11-28"))}

if __name__ == "__main__":
    f = pd.read_parquet(ROOT / "data/processed/station_features.parquet")
    p = pd.read_parquet(ROOT / "data/processed/panel.parquet", filters=[("fuel", "==", "Gazole")])
    p["day"] = pd.to_datetime(p.day)
    mean = lambda span: p[p.day.between(*span)].groupby("station_id").price_ct.mean()  # noqa: E731
    d = pd.DataFrame({k: mean(post) - mean(pre) for k, (pre, post) in WINDOWS.items()}).reset_index().merge(f[~f.motorway], on="station_id")
    cols = list(WINDOWS)
    d[cols] -= d[~d.corsica & d.brand_group.isin(SUPERMARKETS)][cols].median()
    d["group"] = None
    d.loc[d.corsica & d.brand_group.eq("total"), "group"] = "Corsica: TotalEnergies"
    d.loc[d.corsica & d.brand.map(norm).eq("vito"), "group"] = "Corsica: Vito"
    d.loc[d.corsica & d.brand_group.eq("other_fuel_brand") & ~d.brand.map(norm).eq("vito"), "group"] = "Corsica: other fuel brands"
    d.loc[~d.corsica & d.brand_group.eq("total"), "group"] = "Mainland: TotalEnergies"
    d.loc[~d.corsica & d.own_group.eq("other_brand"), "group"] = "Mainland: all rivals"
    out = d.groupby("group")[cols].median().round(1).join(d.groupby("group").size().rename("stations"))
    out.to_csv(ROOT / "results/corsica.csv")
    print(out.to_string())
