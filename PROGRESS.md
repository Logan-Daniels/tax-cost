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
| Boston | FY2026 assessment: 184,552 records with `GROSS_TAX` ($3,588 million) and land and total values; 99.98% join to the 2025 parcels on `GIS_ID`/`MAP_PAR_ID` | FY27 adopted operating budget, open data, by cabinet, department and program ($4.94 billion) | to find (street segments) | pilot, data downloaded |
| Calgary | Current Year Property Assessments (Parcel), with polygons, assessed value split residential and non-residential, assessment class; tax = value × the year's municipal rates | budget documents | open | next |

## Done
- 2026-10-21: repo set up; Boston's assessment, parcels and budget downloaded and checked (above).
