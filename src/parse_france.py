"""Parse the 2022 prix-carburants XML archive into Parquet tables and a DuckDB database.

Outputs (data/processed/):
  fr_stations.parquet   one row per point of sale: id, lat, lon, postcode, pop (A=motorway, R=road), address, town
  fr_prices.parquet     one row per price record: station_id, fuel, ts, price (EUR/l), raw (no cleaning)
  fuel.duckdb           both tables

Usage: python -I src/parse_france.py
"""
import pathlib
import xml.etree.ElementTree as ET
import zipfile

import duckdb
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZIP = ROOT / "data" / "raw" / "france_2022" / "PrixCarburants_annuel_2022.zip"
OUT = ROOT / "data" / "processed"


def parse():
    stations, prices = [], {"station_id": [], "fuel": [], "ts": [], "price": []}
    with zipfile.ZipFile(ZIP) as z, z.open("PrixCarburants_annuel_2022.xml") as f:
        for _, el in ET.iterparse(f, events=("end",)):
            if el.tag != "pdv":
                continue
            sid = int(el.get("id"))
            lat, lon = el.get("latitude"), el.get("longitude")
            stations.append({
                "station_id": sid,
                "lat": float(lat) / 100000 if lat else None,
                "lon": float(lon) / 100000 if lon else None,
                "postcode": el.get("cp"),
                "pop": el.get("pop"),
                "address": (el.findtext("adresse") or "").strip(),
                "town": (el.findtext("ville") or "").strip(),
                "n_services": len(el.findall("services/service")),
            })
            for p in el.findall("prix"):
                v, ts = p.get("valeur"), p.get("maj")
                if v is None or ts is None:
                    continue
                prices["station_id"].append(sid)
                prices["fuel"].append(p.get("nom"))
                prices["ts"].append(ts)
                prices["price"].append(float(v))
            el.clear()
    st = pd.DataFrame(stations)
    pr = pd.DataFrame(prices)
    pr["ts"] = pd.to_datetime(pr["ts"], format="ISO8601")
    pr["fuel"] = pr["fuel"].astype("category")
    return st, pr


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    st, pr = parse()
    st.to_parquet(OUT / "fr_stations.parquet", index=False)
    pr.to_parquet(OUT / "fr_prices.parquet", index=False)
    con = duckdb.connect(str(OUT / "fuel.duckdb"))
    con.execute("CREATE OR REPLACE TABLE fr_stations AS SELECT * FROM read_parquet(?)", [str(OUT / "fr_stations.parquet")])
    con.execute("CREATE OR REPLACE TABLE fr_prices AS SELECT * FROM read_parquet(?)", [str(OUT / "fr_prices.parquet")])
    print("stations:", len(st), " price records:", len(pr))
    print(con.execute("SELECT fuel, count(*) n, min(price), median(price), max(price) FROM fr_prices GROUP BY 1 ORDER BY 2 DESC").df())
    print(con.execute("SELECT pop, count(*) FROM fr_stations GROUP BY 1").df())
    con.close()
