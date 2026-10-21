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
