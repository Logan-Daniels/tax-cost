# Decisions

- 2026-10-21: One method for every city, so the comparison is fair. For each lot: the City's own property tax (where a
  tax notice also carries school or regional levies, only the City's share), minus the lot's share of the cost of City
  services, with the costs scaled to the same total as the tax, so the balance adds up to zero across the city and
  shows how the property tax is shared out against what serving each place costs. This is Vancouver's method.
- Services counted: the City's operating budget for its own services. Left out on both sides: schools (Boston, New York
  and Washington run theirs; Canadian cities don't) and self-funded utilities (water, sewer and the like, paid by fees),
  so the cities compare like with like. Pensions, benefits and debt stay in, spread with the services.
- Spreading the costs, as in Vancouver: street and transportation spending along the streets, each lot taking the
  share of street beside it (points every 10 m to the nearest lot within 60 m); parks, recreation and debt over all lot
  land by area; police, fire, libraries, planning, general government and the rest over taxed lot land by area.
- Hectare grid: 100 m squares in each city's metric projection, every lot's tax, cost and balance shared by area of
  overlap, as `vancouver-land` does.
- The multi-city work lives in this repo (`tax-cost`), apart from `vancouver-land`, whose page keeps its Vancouver-only
  sections (parking, the Broadway Subway); Vancouver joins the comparison through the common method.
- 2026-10-21 (Calgary): police, fire, libraries and the other services for people and buildings are spread over taxed lots with a building (by lot area), not over all taxed land. Spread over all taxed land, Calgary's 27,000 hectares of farm, vacant and undeveloped land inside its limits took a third of those costs and made its detached houses look as if they paid more than their way. Vacant and farm land still take their share of street spending, parks and debt. The same rule now applies to Boston and Vancouver; the Vancouver land page keeps its own method.
- 2026-10-21 (map): squares, not parcels, stay the unit on the map: parcel columns for Calgary alone would be 410,000 polygons. Each square is coloured by its land use instead (the use paying most of its tax if it's above zero, the use covering most of its lots if below), and lists its uses in the hover box. Columns below zero go below the ground, as in Urban3's cost-of-service maps, which MapLibre's own extrusions can't do, hence deck.gl.
- 2026-12-03: A Quebec municipality whose 2026 MAMH budget forecasts give no general property tax rates (Oka, Saint-Sulpice) is left out by name rather than drawn as squares of zero tax and cost.
- 2026-12-03: Blank areas are explained for every place from data/gaps.json, checked against pipeline.gaps (enclosed holes of 15 ha or more and the region members filling them), MAMH's municipal list and the builders' notes; where no member fills a hole, it is named from its location only when it matches a known enclave, and described generally otherwise.
- 2026-12-03: The page opens on the place in the address, or else one in the visitor's country (Vancouver for Canada and anywhere else, New York City for the US, London for the UK).
- 2026-12-03: A Quebec municipality whose 2026 MAMH budget forecasts give no general property tax rates (Oka, Saint-Sulpice) is left out by name rather than drawn as squares of zero tax and cost, which looked like data.
- 2026-12-03: Blank areas are explained for every place from data/gaps.json, checked against pipeline.gaps (enclosed holes of 15 ha or more and the region members filling them), MAMH's municipal list and the builders' notes. Names come from the data where a region member fills a hole; otherwise from the hole's location, matched to a known enclave (Hamtramck and Highland Park, Glendale and Holly Hills, Maywood Park, Baldwin) or described generally (water, parks, land with no lot).
- 2026-12-03: The page opens on the place in the address, or else one in the visitor's country (Vancouver for Canada and anywhere else, New York City for the US, London for the UK), so a first visit shows a familiar city; every view has its own link.
- 2026-12-03: Montréal lots whose outlines cover 90% of each other are one lot (montreal.merge_stacked): condominium complexes that give each unit its own copy of the common lot otherwise counted the land, and the costs spread by area, once per unit.
- 2026-12-03: The dashboard's example hectares are the one paying most and the hectare of homes with an ordinary tax bill falling furthest short, so a visitor isn't sent to a square whose figures are doubtful (charged over ten times the place's median cost, or taxed under a quarter of its median square of homes).
- 2026-12-04: The site's grids are compact columns of integers (pipeline/compact.py) rather than GeoJSON: a sixth of the size, so pages load faster and each rebuild adds a third as much to the site repo (559 MB of the 750 MB limit before the switch). The pipeline keeps its GeoJSON in data/web for its own steps.
- 2026-12-05: Chicago's street centreline leaves out what the City's street budget doesn't pay for: expressways and their ramps (the state's), O'Hare's runways and taxiways (the airport's own fund), haul and tank-farm roads, rivers and canals and the Riverwalk; the lower levels of Wacker and the other tiered streets stay, as real City streets.
- 2026-12-05: Quebec roll points shared by three or more units count a repeated land area of 1,000 m2 or more once (copies of a condominium complex's common lot), and standalone Quebec cities drop units more than 100 m outside their OpenStreetMap limits.
