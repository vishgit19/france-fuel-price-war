"""Link French price-reporting stations (no brand field) to OpenStreetMap stations (brand tags).

Ground truth: OSM stations tagged ref:FR:prix-carburants carry the official station id.
Blind matcher: never looks at that tag. Candidates within RADIUS_M (haversine BallTree), scored by
distance and fuzzy address similarity (rapidfuzz), then assigned one-to-one greedily by score.
We report precision/recall of the blind matcher on the ground-truth subset for a distance-only
baseline and for the combined score, pick a score threshold that keeps precision >= 0.95 on held-out
ground truth, and build the final link: official id where present, blind match otherwise.

Outputs: data/processed/osm_stations.parquet, station_links.parquet, results/linkage_eval.json
"""
import json
import pathlib
import re
import unicodedata

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sklearn.neighbors import BallTree

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
EARTH_M = 6_371_000
RADIUS_M = 1500
TARGET_PRECISION = 0.97
TOTAL_BRANDS = {"totalenergies", "total", "total access", "totalenergies access"}
SEED = 0


def norm(s):
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(avenue|av)\b", "av", s)
    s = re.sub(r"\b(route|rte)\b", "rte", s)
    s = re.sub(r"\b(boulevard|bd)\b", "bd", s)
    s = re.sub(r"\b(rn|n)\s?(\d+)", r"rn\2", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_osm():
    raw = json.load(open(ROOT / "data" / "raw" / "osm" / "france_fuel_stations_overpass.json", encoding="utf-8"))
    rows = []
    for e in raw["elements"]:
        t = e.get("tags", {})
        lat = e.get("lat", e.get("center", {}).get("lat"))
        lon = e.get("lon", e.get("center", {}).get("lon"))
        if lat is None:
            continue
        refs = [r.strip() for r in str(t.get("ref:FR:prix-carburants", "")).split(";") if r.strip().isdigit()]
        rows.append({
            "osm_id": f'{e["type"][0]}{e["id"]}', "lat": lat, "lon": lon,
            "brand": t.get("brand"), "name": t.get("name"), "operator": t.get("operator"),
            "osm_addr": " ".join(filter(None, [t.get("addr:housenumber"), t.get("addr:street"), t.get("addr:city")])),
            "postcode": t.get("addr:postcode"), "refs": [int(r) for r in refs],
        })
    osm = pd.DataFrame(rows)
    osm["brand_norm"] = osm["brand"].map(norm)
    return osm


def mainland(df):
    return df[df.lat.between(41.3, 51.2) & df.lon.between(-5.3, 9.7)].copy()


FEATURES = ["log_dist", "dist_rank", "n_cand", "gap_next", "addr_sim", "has_addr", "postcode_match", "has_postcode"]


def candidates(fr, osm):
    tree = BallTree(np.radians(osm[["lat", "lon"]].values), metric="haversine")
    idx, dist = tree.query_radius(np.radians(fr[["lat", "lon"]].values), r=RADIUS_M / EARTH_M,
                                  return_distance=True, sort_results=True)
    rows = []
    fr_text = (fr["address"].map(norm) + " " + fr["town"].map(norm)).values
    osm_text = (osm["osm_addr"].map(norm) + " " + osm["name"].map(norm)).values
    osm_pc, fr_pc = osm["postcode"].fillna("").astype(str).values, fr["postcode"].fillna("").astype(str).values
    for i, (ii, dd) in enumerate(zip(idx, dist)):
        dm = dd * EARTH_M
        for k, (j, d) in enumerate(zip(ii, dm)):
            has_addr = bool(osm["osm_addr"].iat[j].strip())
            sim = fuzz.token_set_ratio(fr_text[i], osm_text[j]) / 100 if osm_text[j].strip() else 0.0
            nxt = dm[k + 1] if k + 1 < len(dm) else RADIUS_M
            rows.append((fr.station_id.iat[i], osm.osm_id.iat[j], d, np.log1p(d), k, len(dm),
                         np.log1p(nxt) - np.log1p(d), sim, has_addr,
                         bool(osm_pc[j]) and osm_pc[j] == fr_pc[i], bool(osm_pc[j])))
    c = pd.DataFrame(rows, columns=["station_id", "osm_id", "dist_m"] + FEATURES)
    c[FEATURES] = c[FEATURES].astype(float)
    # Baseline: distance only.
    c["score_dist"] = 1 - c.dist_m / RADIUS_M
    return c


def fit_learned(c, calib):
    """Logistic regression on candidate pairs of calibration stations; label = official pair."""
    from sklearn.linear_model import LogisticRegression
    tr = c[c.station_id.isin(calib.station_id)].merge(calib, on="station_id")
    y = (tr.osm_id == tr.osm_id_true).astype(int)
    model = LogisticRegression(max_iter=2000, C=1.0).fit(tr[FEATURES], y)
    c["score_learned"] = model.predict_proba(c[FEATURES])[:, 1]
    return dict(zip(FEATURES, np.round(model.coef_[0], 3)))


def greedy_assign(c, score):
    c = c.sort_values(score, ascending=False)
    used_s, used_o, keep = set(), set(), []
    for r in c.itertuples():
        if r.station_id in used_s or r.osm_id in used_o:
            continue
        used_s.add(r.station_id); used_o.add(r.osm_id); keep.append(r.Index)
    return c.loc[keep]


def evaluate(assign, truth, score, thr):
    a = assign[assign[score] >= thr]
    m = a.merge(truth, on="station_id", how="inner", suffixes=("", "_true"))
    tp = int((m.osm_id == m.osm_id_true).sum())
    return {"threshold": thr, "predicted_on_truth": len(m), "correct": tp,
            "precision": tp / len(m) if len(m) else None, "recall": tp / len(truth)}


if __name__ == "__main__":
    fr = mainland(pd.read_parquet(PROC / "fr_stations.parquet").dropna(subset=["lat", "lon"]))
    osm = mainland(load_osm())
    osm.drop(columns="refs").to_parquet(PROC / "osm_stations.parquet", index=False)

    truth = osm.explode("refs").dropna(subset=["refs"]).rename(columns={"refs": "station_id"})
    truth["station_id"] = truth.station_id.astype(int)
    truth = truth[truth.station_id.isin(fr.station_id)].drop_duplicates("station_id", keep=False)
    truth = truth[["station_id", "osm_id"]].rename(columns={"osm_id": "osm_id_true"})

    # Calibrate thresholds on one half of the ground truth, report on the other half.
    rng = np.random.default_rng(SEED)
    calib_ids = set(rng.choice(truth.station_id.values, size=len(truth) // 2, replace=False))
    calib, test = truth[truth.station_id.isin(calib_ids)], truth[~truth.station_id.isin(calib_ids)]

    c = candidates(fr, osm)
    report = {"fr_mainland_stations": len(fr), "osm_mainland_stations": len(osm),
              "ground_truth_links": len(truth), "radius_m": RADIUS_M, "target_precision": TARGET_PRECISION,
              "learned_coefficients": fit_learned(c, calib)}
    for score in ["score_dist", "score_learned"]:
        assign = greedy_assign(c, score)
        grid = [evaluate(assign, calib, score, t) for t in np.round(np.arange(0, 1.0, 0.01), 2)]
        ok = [g for g in grid if g["precision"] and g["precision"] >= TARGET_PRECISION]
        thr = min(g["threshold"] for g in ok) if ok else 0.99
        report[score] = {"chosen_threshold": thr, "calibration": evaluate(assign, calib, score, thr),
                         "test": evaluate(assign, test, score, thr), "test_no_threshold": evaluate(assign, test, score, 0.0)}
        if score == "score_learned":
            best = assign[assign[score] >= thr]

    # Final link: official ids first, blind matches for the remaining stations.
    official = truth.rename(columns={"osm_id_true": "osm_id"}).assign(link="official_id")
    blind = best[~best.station_id.isin(official.station_id) & ~best.osm_id.isin(official.osm_id)]
    links = pd.concat([official, blind[["station_id", "osm_id"]].assign(link="spatial_fuzzy")])
    links = links.merge(osm[["osm_id", "brand", "brand_norm", "name"]], on="osm_id", how="left")
    links["total_network"] = links.brand_norm.isin(TOTAL_BRANDS)
    links["elan"] = links.brand_norm.eq("elan")
    links.to_parquet(PROC / "station_links.parquet", index=False)

    report["final_links"] = links.link.value_counts().to_dict()
    report["fr_stations_linked_share"] = round(links.station_id.nunique() / len(fr), 4)
    report["total_network_stations"] = int(links.total_network.sum())
    report["top_brands"] = links.brand.value_counts().head(15).to_dict()
    RES.mkdir(exist_ok=True)
    (RES / "linkage_eval.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
