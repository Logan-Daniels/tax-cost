# Tax minus service cost, city by city: progress

The Vancouver land study (`~/Documents/GitHub/vancouver-land`, page `/projects/vancouver-land/`) sets each hectare's City
property tax against its share of what City services cost. Logan asked (21 October 2026) to extend it to many other
cities, choosing those with the best data on the cost of municipal services against tax revenue. This repo holds the
multi-city version; Vancouver stays as the detailed case study and joins the comparison.

## Plan

1. Boston (pilot): build the common pipeline on it. Then a site page with a city selector, the 3D hectare map and a
   comparison of the cities.
2. Calgary, then Edmonton, Winnipeg and Montréal in Canada; Philadelphia, Washington, New York and others in the US;
   wherever parcels, their tax (or value and rates) and the city's operating budget by service are all open.
3. Vancouver recomputed with the common method from `vancouver-land`'s outputs, so every city is measured the same way.

## City data checked

| City | Parcels with tax | Budget by service | Streets | Status |
|---|---|---|---|---|
| Boston | FY2026 assessment: 184,552 records with `GROSS_TAX` ($3,588 million) and land and total values; 99.98% join to the 2025 parcels on `GIS_ID`/`MAP_PAR_ID` | FY27 adopted operating budget, open data, by cabinet, department and program ($4.94 billion) | Boston Street Segments (SAM), 19,440 segments | pilot built (not yet on the site) |
| Calgary | Current Year Property Assessments (Parcel), with polygons, assessed value split residential and non-residential, assessment class; tax = value × the year's municipal rates | 2026 budget as approved, by department and business unit (PDF) | Street Centreline (Socrata 4dx8-rtm5) | built, live |

## Done
- 2026-10-21, run 6: the map redone in Urban3's cost-of-service style, at Logan's request. **Live** on `/projects/tax-cost/`.
  - `TaxCostMap.astro` now draws the squares with deck.gl (`@deck.gl/core`, `layers`, `mapbox` 9.1, added to the site) over the MapLibre streets: columns coloured by land use rise above the map where a square pays more than its services cost and sink below it where it pays less (each square's polygon placed at minus its depth, then extruded up to the ground), under a faint glass ground. Tilting further (pitch up to 85°) looks under the ground. A colour switch keeps the old red-to-teal scale.
  - Land use per square: the grid now carries `u` (the class covering most of its lot area), `ut` (the class paying most of its tax) and `m` (the classes' shares, such as `h73,p27`); a square above zero takes the colour of `ut`, one below of `u`, so a tower on a mostly public block shows as the tower. Seven classes shared by every city: houses, apartments and condominiums, commercial and downtown, industrial, exempt and public, vacant, other.
  - Under the map, a strip for the chosen city: each land use's share of the lot land as width and its balance per hectare as height, above or below a line.
  - The hover box lists the square's land uses and their shares with its tax, cost and balance.
- 2026-10-21, run 5: Calgary built and **live** on `/projects/tax-cost/` (three cities now).
  - 410,768 parcels (the roll's CPIDs, condominium units summed), 2026 municipal tax $2,521 million: each record's value times its class rate, exempt records taken out by use code (non-residential S, P and X codes, public utility and park lots; residential X codes), and each class scaled to the bylaw's levy (residential × 1.008, non-residential × 0.799, the gap from exempt property the codes don't catch). Budget: the tax-supported total $4,523 million (utilities, $984 million, already out): Mobility $221 million along 10,926 km of streets (94.8% of points within 60 m of a lot), parks, recreation and the contribution to capital $567 million over all lots, the rest over taxed lots with buildings.
  - New rule for every city (DECISIONS.md): the people-and-building services go over taxed lots with a building, not all taxed land, after Calgary's 19,800 hectares of farm and vacant land had taken a third of them. Boston and Vancouver rebuilt: Boston's houses 0.51, Vancouver's 0.65 (little changed); Calgary's 0.81.
  - Calgary's grid is 81,375 squares, 18.8 MB (1.9 MB gzipped), with coordinates now at 4 decimals (about 10 m) for every city.
  - Tax for every dollar of services, by class (Boston, Calgary, Vancouver): houses 0.51, 0.83, 0.65; apartments and condominiums 2.10, 2.43, 1.33; commercial 1.96, 3.92, 3.70; industrial 0.33, 0.97, 1.39. Hectares paying their way: 12%, 25%, 19%.
- 2026-10-21, run 4: Calgary's sources gathered (not built yet).
  - Assessment: City of Calgary, Current Year Property Assessments (Parcel), Socrata `4bsw-nn7w`, 2026 roll: 606,171 records (residential $363.7 billion, non-residential $110.6 billion, farm land $41 million) with MULTIPOLYGON WKT, assessed value split RE/NR/FL, sub-property use and community; downloaded as CSV (321 MB, `data/raw/calgary/assessments_2026.csv`). There's no exempt flag, so exempt land has to come from the sub-property use codes (schools S2xx, hospitals S301, parks P0xx, public utility lots, municipal buildings S507 and so on, list `5843-8tyj`), checked against the bylaw's non-taxable totals.
  - Tax: Bylaw 9M2026 (2026 Property Tax Bylaw, via Alberta Municipal Affairs' copy): municipal rates residential 0.0038906 ($1,378.4 million on $354.3 billion taxable), non-residential 0.0179986 ($1,141.2 million on $63.4 billion), farm land 0.0339557 ($1.3 million); non-taxable residential $5.2 billion and non-residential $27.5 billion. The provincial (school) requisition is left out.
  - Budget: "2026 Budget as approved Dec 3 2025" (City of Calgary, 158 pages, `budget_2026_approved.pdf`), operating expenditures by department, 2026: Operational Services $2,031 million, Community Services $713 million, Calgary Police Service $678 million, Corporate Services $432 million, Corporate Programs $226 million, Planning & Development Services $262 million, Civic Partners $154 million, Infrastructure Services $106 million, Council $15 million (departmental total $4,618 million, plus $890 million of contributions to capital and reserves). Still to do: the business-unit pages, to take out the self-supported utilities (water, wastewater, stormwater, waste and recycling) and to pick out Mobility (streets), Calgary Transit, Parks and recreation.
- 2026-10-21, run 3: Vancouver on the common method (`pipeline/cities/vancouver.py`, from `vancouver-land`'s lots, utilities left out) and the site page **live** at `/projects/tax-cost/` (new `TaxCostMap.astro`, a city selector over the same 3D columns; `src/content/projects/tax-cost.mdx`; `pipeline/sync_site.py` copies the grids to `public/data/tax-cost/` and writes `src/data/tax-cost/cities.json`). The Vancouver land page links to it.
  - Each group carries a comparison class (houses, multi, commercial, industrial, public, vacant); the page compares the tax-to-cost ratio by class, which doesn't depend on currency. Houses: Boston 0.53, Vancouver 0.66; commercial and downtown: 2.06 and 3.67. Hectares above zero: 12% and 19%; paid over cost as a share of the tax: 56% and 33%.
  - Vancouver here differs slightly from its own page, which counts the utilities along the mains: detached houses −$72,000 a hectare against −$67,000.
  - Method question still open: police, fire and the rest are spread by lot area (both cities), which charges vacant and industrial land as much per hectare as housing. Kept for now, said in the caveats.
- 2026-10-21, run 2: Boston's pipeline (`pipeline/common.py`, `pipeline/cities/boston.py`) runs end to end; outputs in `data/web/boston/` (`grid.geojson`, 14,665 squares, 3.6 MB; `summary.json`). Not on the site yet.
  - 98,510 lots (2025 parcels dissolved by `MAP_PAR_ID`, made valid), FY2026 tax $3,582 million (99.82% of the roll matched). Budget: FY26 appropriation from the open operating budget ($4,913 million; the file's last row is a grand total, dropped), less schools (Education Cabinet and charter school tuition, $1,959 million): streets cabinet $252 million along 1,719 km of streets (state limited-access highways and ramps, CFCC A1 and A6, left out; 99.8% of points within 60 m of a lot), parks and debt service $347 million over all lots, the other $2,355 million over taxed lots. Costs scaled to the tax total (× 1.212).
  - Balance per hectare of lot: condominiums +$1.06 million (+$753 million in all), commercial +$576,000 (+$640 million), mixed +$429,000; apartment buildings −$98,000; one- to three-family houses −$240,000 (−$647 million); vacant land −$427,000; exempt land −$73,000 (−$565 million on 7,700 ha, the airport, parks and campuses). 1,743 of 14,665 squares above zero.
  - To think about before more cities: spreading police, fire and the rest by lot area charges vacant and industrial land as much per hectare as housing; Vancouver does the same, so any change should go to both.
- 2026-10-21: repo set up; Boston's assessment, parcels and budget downloaded and checked (above).
