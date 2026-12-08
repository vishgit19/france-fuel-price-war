"""Spatial competition features, a map, and a first-stage check of the TotalEnergies discount.

For every mainland French price-reporting station:
  brand_group      see brands.py
  own_group        total_network / elan / other_brand / unknown (unknown = unlinked or no usable brand tag)
  d_total_m        distance to the nearest OSM TotalEnergies-network station that is not on a motorway
                   (excluding its own OSM match)
  d_discount_m     same, for the whole discounting network: TotalEnergies plus Elan (Total's rural brand,
                   whose prices fell by about as much on 1 Sep 2022)
  corsica          postcode 20xxx
  n_nontotal_2km/5km/10km/20km   OSM stations outside the Total/Elan network within radius (excluding itself,
                   truck-only and gas-only sites)
  motorway         pop == 'A'

First-stage check: mean daily price (last observation per station-day, plausible range only) of
Total-network vs other stations from 15 Aug to 15 Sep 2022. If the linkage is right, the gap should
widen by roughly the announced 20 ct/l discount on 1 Sep 2022 (minus any rival response).

Outputs: data/processed/station_features.parquet, figures/*.png, results/first_stage.csv
"""
import pathlib
import sys

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.neighbors import BallTree  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from brands import brand_group  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC, FIG, RES = ROOT / "data" / "processed", ROOT / "figures", ROOT / "results"
EARTH_M = 6_371_000
PRICE_RANGE = (0.8, 3.0)


def features():
    fr = pd.read_parquet(PROC / "fr_stations.parquet")
    fr = fr[fr.lat.between(41.3, 51.2) & fr.lon.between(-5.3, 9.7)].copy()
    osm = pd.read_parquet(PROC / "osm_stations.parquet")
    osm["brand_group"] = [brand_group(*t) for t in zip(osm.brand, osm.name, osm.operator)]
    links = pd.read_parquet(PROC / "station_links.parquet")[["station_id", "osm_id", "link"]]
    fr = fr.merge(links, on="station_id", how="left").merge(osm[["osm_id", "brand", "brand_group"]], on="osm_id", how="left")
    fr["brand_group"] = fr.brand_group.astype(object).where(fr.osm_id.notna(), "unknown")
    fr["own_group"] = fr.brand_group.map({"total": "total_network", "elan": "elan", "unknown": "unknown",
                                          "truck_or_gas": "unknown"}).fillna("other_brand")

    motorway_osm = set(fr.loc[fr["pop"].eq("A") & fr.osm_id.notna(), "osm_id"])
    road = osm[~osm.osm_id.isin(motorway_osm)]
    tot = road[road.brand_group.eq("total")].reset_index(drop=True)
    q = np.radians(fr[["lat", "lon"]].values)
    for col, targets in (("d_total_m", tot), ("d_discount_m", road[road.brand_group.isin(["total", "elan"])])):
        dist, idx = BallTree(np.radians(targets[["lat", "lon"]].values), metric="haversine").query(q, k=2)
        first_is_self = targets.osm_id.values[idx[:, 0]] == fr.osm_id.values
        fr[col] = np.where(first_is_self, dist[:, 1], dist[:, 0]) * EARTH_M

    oth = osm[~osm.brand_group.isin(["total", "elan", "truck_or_gas"])]
    a_tree = BallTree(np.radians(oth[["lat", "lon"]].values), metric="haversine")
    self_counted = fr.osm_id.isin(oth.osm_id).astype(int)
    for km in (2, 5, 10, 20):
        fr[f"n_nontotal_{km}km"] = a_tree.query_radius(q, r=km * 1000 / EARTH_M, count_only=True) - self_counted
    fr["motorway"] = fr["pop"].eq("A")
    fr["corsica"] = fr.postcode.str.startswith("20")
    fr.to_parquet(PROC / "station_features.parquet", index=False)
    return fr, tot


def plot_map(fr, tot):
    FIG.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 8))
    km = np.clip(fr.d_total_m / 1000, 0, 20)
    sc = ax.scatter(fr.lon, fr.lat, c=km, s=2, cmap="viridis_r", linewidths=0)
    ax.scatter(tot.lon, tot.lat, s=1.5, c="#d62728", linewidths=0, label="TotalEnergies network (OSM)")
    ax.set_aspect(1 / np.cos(np.radians(46.5)))
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_title("French fuel stations (2022): distance to nearest TotalEnergies station")
    fig.colorbar(sc, ax=ax, shrink=0.7, label="km to nearest TotalEnergies station (capped at 20)")
    ax.legend(loc="lower left", markerscale=6, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "map_distance_to_total.png", dpi=160); plt.close(fig)


def first_stage(fr):
    con = duckdb.connect()
    con.register("feat", fr[["station_id", "own_group", "d_total_m"]])
    daily = con.execute(f"""
        WITH p AS (
          SELECT station_id, fuel, CAST(ts AS DATE) AS day, arg_max(price, ts) AS price
          FROM read_parquet('{(PROC / "fr_prices.parquet").as_posix()}')
          WHERE price BETWEEN {PRICE_RANGE[0]} AND {PRICE_RANGE[1]}
            AND ts >= TIMESTAMP '2022-08-15' AND ts < TIMESTAMP '2022-09-16'
            AND fuel IN ('Gazole', 'E10')
          GROUP BY 1, 2, 3)
        SELECT p.fuel, p.day, f.own_group, avg(p.price) AS mean_price, count(*) AS n
        FROM p JOIN feat f USING (station_id)
        GROUP BY 1, 2, 3 ORDER BY 1, 2, 3""").df()
    daily.to_csv(RES / "first_stage.csv", index=False)
    wide = daily.pivot_table(index=["fuel", "day"], columns="own_group", values="mean_price")
    wide["gap_total_minus_other"] = wide["total_network"] - wide["other_brand"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, fuel in zip(axes, ["Gazole", "E10"]):
        g = wide.loc[fuel, "gap_total_minus_other"]
        ax.plot(g.index, g.values * 100, marker="o", ms=3)
        ax.axvline(pd.Timestamp("2022-09-01"), color="grey", ls="--", lw=1)
        ax.axhline(0, color="black", lw=0.5)
        ax.set_title(f"{fuel}: TotalEnergies minus other brands"); ax.set_ylabel("ct/l")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(); fig.savefig(FIG / "first_stage_gap.png", dpi=160); plt.close(fig)
    pre = wide.loc[(slice(None), slice("2022-08-22", "2022-08-31")), "gap_total_minus_other"].groupby("fuel").mean()
    post = wide.loc[(slice(None), slice("2022-09-02", "2022-09-11")), "gap_total_minus_other"].groupby("fuel").mean()
    return ((post - pre) * 100).round(1)


if __name__ == "__main__":
    fr, tot = features()
    plot_map(fr, tot)
    print(fr.own_group.value_counts().to_dict())
    print("d_total_m quantiles (m):", fr.d_total_m.quantile([.1, .25, .5, .75, .9]).round(0).to_dict())
    print("change in Total-minus-other gap, 2-11 Sep vs 22-31 Aug (ct/l):", first_stage(fr).to_dict())
