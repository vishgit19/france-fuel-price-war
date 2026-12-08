# Does a price war spread? TotalEnergies' 2022 fuel discount and its rivals

On 1 September 2022, TotalEnergies cut pump prices by 20 ct/l across its French network. **Did rival stations nearby follow?**

**On the mainland, no.** TotalEnergies and Elan diesel fell by 17.5 ct/l relative to rivals. Rivals within 2 km moved by +0.14 ct/l relative to rivals more than 10 km away (95% interval −0.04 to +0.32), which is no detectable local response. In Corsica, the competing Vito network matched the cut almost exactly.

![Diesel price and the near-far gap](figures/passthrough.png)

## What I did

| Step | Method | Code |
|---|---|---|
| Collect | French open price data (5.0 million price records), OpenStreetMap brands | `download.py`, `parse_france.py` |
| Link records | Spatial candidates + fuzzy address matching + logistic regression | `link_osm.py` |
| Spatial features | Distance to the discounting network, local station density | `spatial_features.py` |
| Panel | Station × day prices, carried forward up to 14 days, stockouts removed (DuckDB) | `build_panel.py` |
| Econometrics | Difference-in-differences and event study, high-dimensional fixed effects, clustered errors | `did.py` |
| Diagnosis | Why the placebo failed, and a correction | `passthrough.py` |
| Causal ML | Double ML by type of rival | `causal_ml.py` |
| Optimization | Refuelling and fuel-card choice for a delivery fleet (MILP) | `refuel_milp.py` |

## Results

**1. Linking stations to brands.** The price data has no brand field. On held-out stations with a known official id, the matcher reaches 96.8% precision and 80.4% recall, against 96.3% and 65.5% for distance alone. With official ids added, 96% of stations selling diesel in August 2022 are linked.

**2. The planned design failed its own checks.** I fixed the main specification before estimating any spillover. It gave about zero for September, and a significant +0.4 to +0.6 ct/l within 3 km when Total's earlier discount ended in May, which looks like a spillover. But a placebo on 1 August, when nothing happened, gave almost +1 ct/l, and the pre-trend test rejects.

**3. The cause is the speed of pass-through.** Rivals near a discounter follow diesel costs faster than remote ones, so every price swing opens a temporary gap. Recent cost changes explain 88% of the daily gap between 23 May and 31 August. Controlling for them cuts the typical placebo error from 0.61 to 0.20 ct/l, and the May "effect" disappears. This step was added after seeing the failed placebo.

| Rivals within 2 km, against > 10 km | Without cost controls | With cost controls |
|---|---|---|
| Spring discount active (25 Apr–15 May) | −0.06 [−0.51, 0.40] | −0.07 [−0.21, 0.06] |
| September discount active (8–26 Sep) | −0.26 [−0.65, 0.12] | **+0.14 [−0.04, 0.32]** |
| Typical placebo error | 0.61 | 0.20 |

At 2–5 km the September estimate is +0.29 [0.16, 0.41]: slightly higher prices, not cuts.

**4. No type of rival clearly responded.** Double ML gives −0.06 ct/l [−0.35, 0.22] overall. Supermarkets are also near zero. Estimates for fuel brands and for dense markets are too imprecise to rule out moderate effects. The August placebo is +0.29, so some bias of that size may remain.

**5. Corsica (descriptive).** Median diesel price change relative to mainland supermarkets, ct/l:

| | 20 ct discount starts | 10 ct discount ends | 20 ct becomes 10 ct |
|---|---|---|---|
| TotalEnergies, Corsica | −19.2 | +12.4 | +14.7 |
| Vito, Corsica | −19.4 | +13.0 | +14.8 |
| All rivals, mainland | +0.2 | +0.4 | +0.1 |

**6. What it meant for a delivery fleet.** For six illustrative weekly van tours (4,179 km), optimised refuelling costs €690 a week, against €788 for drivers who fill up when low (−12%). A single TotalEnergies card is optimal. Without the discount, the optimised cost would be €727 and the best single card Intermarché.

## Limitations

- Brand × day effects remove any nationwide response by a chain. The estimates cover **local** spillovers only.
- Rivals more than 10 km away are mostly rural, and may have been affected too.
- Brands come from OpenStreetMap in 2026, so stations that changed brand since 2022 are misclassified.
- The cost measure is the average supermarket pump price, not a wholesale price.
- The main window ends on 26 September because refinery strikes began on the 27th.
- The refuelling model uses straight-line distances × 1.3, and invented tours and vehicle data.

## Reproduce

Python 3.12. The full run takes about 7 minutes after the downloads (41 MB).

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python run_all.py
.venv/Scripts/python -m unittest discover tests
```

On Linux or macOS, use `.venv/bin/python`. A fresh OpenStreetMap download will differ slightly from the December 2026 snapshot used here.

Data sources, cleaning rules and licences: [DATASHEET.md](DATASHEET.md).
