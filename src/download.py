"""Download raw inputs.

1. French fuel-price annual archive for 2022 (prix-carburants open data, Licence Ouverte / Etalab 2.0)
   https://donnees.roulez-eco.fr/opendata/annee/2022
2. OpenStreetMap fuel stations in France (amenity=fuel) via the Overpass API (ODbL,
   (c) OpenStreetMap contributors).

Usage: python -I src/download.py
"""
import hashlib
import json
import pathlib
import time

import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "france-fuel-price-war research script (python-requests)"}

FR_URL = "https://donnees.roulez-eco.fr/opendata/annee/2022"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OVERPASS_QUERY = """
[out:json][timeout:600];
area["ISO3166-1"="FR"][admin_level=2]->.fr;
(
  node["amenity"="fuel"](area.fr);
  way["amenity"="fuel"](area.fr);
);
out center tags;
"""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_france():
    out = RAW / "france_2022" / "PrixCarburants_annuel_2022.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        return out
    with requests.get(FR_URL, headers=UA, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(out, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return out


def fetch_osm():
    out = RAW / "osm" / "france_fuel_stations_overpass.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        return out
    r = requests.post(OVERPASS_URL, data={"data": OVERPASS_QUERY}, headers=UA, timeout=900)
    r.raise_for_status()
    data = r.json()  # validates JSON
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return out


if __name__ == "__main__":
    log = []
    for fn in (fetch_france, fetch_osm):
        p = fn()
        log.append({"file": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256(p),
                    "downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(p.stat().st_mtime))})
        print(log[-1])
    (RAW / "MANIFEST.json").write_text(json.dumps(log, indent=1))
