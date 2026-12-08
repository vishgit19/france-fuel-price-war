# Datasheet

## Sources

| Source | Content | Licence | Retrieved |
|---|---|---|---|
| [Prix des carburants, 2022 archive](https://donnees.roulez-eco.fr/opendata/annee/2022) | 13,645 points of sale, 5.04 million price records, stockouts, closures | Licence Ouverte / Etalab 2.0 | 1 Dec 2026 |
| [OpenStreetMap](https://www.openstreetmap.org/copyright) via Overpass, `amenity=fuel` in France | 12,599 stations, 10,137 with an official station id | ODbL, © OpenStreetMap contributors | 1 Dec 2026 |

SHA-256: French archive `8e800c702d46a54f3e2d81534180ae24f70bd92b095cbf8c2be8bca22a4a0da8`, OSM extract `faa31b503226415a8d014a3905ab01a5c33c4a573ae0deaf4e3f26c739226eeb`.

Raw and station-level data are not in this repository; only aggregate results are. Anyone publishing the linked station table must follow the ODbL share-alike terms. The data contains no personal data beyond business addresses.

## Cleaning rules

- Prices outside 0.80–3.00 EUR/l are dropped.
- The daily price is the last one posted that day, carried forward at most 14 days. 45% of station-days have a price posted the same day.
- Station-days are dropped when an official stockout or temporary closure covers noon (179,903 rows). An open-ended stockout is ignored once a later price is posted.
- Unlinked stations and those without a usable brand tag are never used as rivals.
- Motorway stations are excluded because TotalEnergies ran a separate motorway discount in July and August. Corsica is excluded from the regressions and described separately.

## Discount timeline

| Date (2022) | State discount | TotalEnergies discount |
|---|---|---|
| 1 Apr | 18 ct/l | 10 ct/l, all stations |
| mid-May | 18 ct/l | ends (sources disagree on the date; prices show mid-May) |
| 1 Jul | 18 ct/l | 12 ct/l, motorway stations only |
| 1 Sep | 30 ct/l | 20 ct/l, all stations |
| 16 Nov | 10 ct/l | 10 ct/l (from mid-November) |

Sources: [info.gouv.fr](https://www.info.gouv.fr/actualite/la-remise-carburant-prolongee-jusqua-mi-novembre), [MoneyVox](https://www.moneyvox.fr/energie/actualites/87696/essence-total-annonce-une-reduction-de-10-centimes-par-litre-dans-ses-stations-service), [Motor1](https://fr.motor1.com/news/599845/total-remise-carburant-prix-essence/). Elan, Total's rural brand, is counted as part of the discounting network because its prices fell by about 17 ct/l in September.
