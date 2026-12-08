"""Station x day price panel for diesel (Gazole) and E10, 2022.

Price on day t = last price posted up to the end of day t, carried forward at most MAX_STALE_DAYS days.
A station-day is dropped if an official stockout ("rupture") or temporary closure covers noon of that day.
Open-ended stockouts that start before 2022 only mean "does not sell this fuel"; a later price overrides them.

Outputs: data/processed/panel.parquet (station_id, fuel, day, price_ct, stale_days), stockouts.parquet,
results/panel_summary.json
"""
import json
import pathlib
import xml.etree.ElementTree as ET
import zipfile

import duckdb
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
ZIP = ROOT / "data" / "raw" / "france_2022" / "PrixCarburants_annuel_2022.zip"
FUELS = ("Gazole", "E10")
MAX_STALE_DAYS = 14
PRICE_RANGE = (0.8, 3.0)


def parse_outages():
    rows = []
    with zipfile.ZipFile(ZIP) as z, z.open("PrixCarburants_annuel_2022.xml") as f:
        for _, el in ET.iterparse(f, events=("end",)):
            if el.tag != "pdv":
                continue
            sid = int(el.get("id"))
            for r in el.findall("rupture"):
                if r.get("nom") in FUELS and r.get("debut"):
                    rows.append((sid, r.get("nom"), r.get("debut"), r.get("fin") or None, "stockout"))
            for c in el.findall("fermeture"):
                if c.get("type") == "T" and c.get("debut"):
                    rows += [(sid, fuel, c.get("debut"), c.get("fin") or None, "closure") for fuel in FUELS]
            el.clear()
    o = pd.DataFrame(rows, columns=["station_id", "fuel", "start_ts", "end_ts", "kind"])
    for c in ("start_ts", "end_ts"):
        o[c] = pd.to_datetime(o[c], format="ISO8601", errors="coerce")
    return o


def build(prices, outages, first="2022-01-01", last="2022-12-30"):
    """prices: station_id, fuel, ts, price (EUR/l). outages: station_id, fuel, start_ts, end_ts. Returns the panel."""
    con = duckdb.connect()
    con.register("prices", prices)
    con.register("outages", outages)
    return con.execute(f"""
        WITH d AS (  -- last valid price per station-day
          SELECT station_id, fuel, CAST(ts AS DATE) AS day, arg_max(price, ts) AS price, max(ts) AS last_ts
          FROM prices WHERE price BETWEEN {PRICE_RANGE[0]} AND {PRICE_RANGE[1]} GROUP BY ALL),
        spell AS (  -- each price holds until the next one, or until it is too stale
          SELECT *, least(coalesce(lead(day) OVER w - 1, DATE '{last}'), day + {MAX_STALE_DAYS}, DATE '{last}') AS until
          FROM d WINDOW w AS (PARTITION BY station_id, fuel ORDER BY day)),
        p AS (
          SELECT station_id, fuel, price, last_ts, day AS posted,
                 CAST(unnest(generate_series(day, until, INTERVAL 1 DAY)) AS DATE) AS day
          FROM spell WHERE until >= day)
        SELECT p.station_id, p.fuel, p.day, p.price * 100 AS price_ct, date_diff('day', p.posted, p.day) AS stale_days
        FROM p
        WHERE p.day >= DATE '{first}' AND NOT EXISTS (
          SELECT 1 FROM outages o
          WHERE o.station_id = p.station_id AND o.fuel = p.fuel
            AND o.start_ts <= p.day + INTERVAL 12 HOUR
            AND (o.end_ts > p.day + INTERVAL 12 HOUR
                 OR (o.end_ts IS NULL AND o.start_ts >= p.last_ts)))
        ORDER BY 1, 2, 3""").df()


if __name__ == "__main__":
    out = parse_outages()
    out.to_parquet(PROC / "stockouts.parquet", index=False)
    pr = pd.read_parquet(PROC / "fr_prices.parquet")
    pr = pr[pr.fuel.isin(FUELS)].astype({"fuel": str})
    panel = build(pr, out)
    assert not panel.duplicated(["station_id", "fuel", "day"]).any()
    panel.to_parquet(PROC / "panel.parquet", index=False)
    no_outage = build(pr, out.iloc[:0])
    s = {"rows": len(panel), "dropped_for_stockout_or_closure": len(no_outage) - len(panel),
         "stations": panel.groupby("fuel").station_id.nunique().to_dict(),
         "share_price_posted_same_day": round(float((panel.stale_days == 0).mean()), 3),
         "share_older_than_7_days": round(float((panel.stale_days > 7).mean()), 4),
         "stations_with_price_by_date": {d: panel[panel.day.eq(d)].groupby("fuel").size().to_dict()
                                         for d in ("2022-05-10", "2022-08-25", "2022-09-15", "2022-10-12")}}
    (RES / "panel_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))
