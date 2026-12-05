"""Vancouver on the common method, from the Vancouver land study's lots (`vancouver-land/data/interim`): each lot's
City share of its 2026 tax notices against the City's 2026 operating budget, leaving out the utilities (water, sewers,
garbage and district energy, paid by utility fees), so Vancouver compares with the other cities on the same terms.
The Vancouver land study page keeps its own fuller version, which counts the utilities along the mains.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.vancouver
"""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd

from ..common import stack_agg, merge_stacked, census_homes, statcan_das, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "vancouver", 26910
VL = Path.home() / "Documents" / "GitHub" / "vancouver-land"
CITY_TAX = 1333e6  # the City's own 2026 property tax (2026 operating budget)
# the 2026 operating budget in $ millions, by how it's spread (vancouver-land pipeline/services.py)
BUDGET = {"streets": 142, "every_lot": 192 + 205, "taxed_lot": 526 + 215 + 152 + 126 + 4 + 3 + 45 + 33 + 16 + 7 + 35 + 52 + 70}
LEFT_OUT = 572  # water, sewers, garbage and district energy
CLASS = {"houses": "houses", "rt": "houses", "apartments": "multi", "cd1": "multi", "downtown": "commercial", "highstreet": "commercial",
         "commercial": "commercial", "historic": "commercial", "industrial": "industrial", "exempt": "public", "other": "other"}


def build() -> None:
    p = gpd.read_parquet(VL / "data" / "interim" / "parcels_2026.parquet").to_crs(CRS)
    p = p[p.geometry.notna() & (p.geometry.area > 0)].reset_index(drop=True)
    p, folded = merge_stacked(p, stack_agg(p), order="tax" if "tax" in p.columns else None)  # parcels drawn over the same land
    print(f"  stacked outlines merged: {folded:,} copies")
    p["tax"] = p["levy"] * CITY_TAX / p["levy"].sum()  # the City's share of every notice
    p["taxed"] = p["group"] != "exempt"
    p["served"] = p["taxed"] & (p["impr"] > 0)  # with a building
    streets = gpd.read_file(VL / "data" / "raw" / "pavement-condition-rating-2023.geojson").to_crs(CRS)
    p["homes"] = census_homes(p, statcan_das("59", CRS), residential=('houses', 'rt', 'apartments', 'cd1'))  # 2021 census dwellings by dissemination area (common.census_homes)
    cost, info = spread(p, streets.geometry, {k: v * 1e6 for k, v in BUDGET.items()})
    k = p["tax"].sum() / cost.sum()
    p["cost"], p["value"] = cost * k, p["value"]
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Vancouver", "country": "Canada", "centre": [49.2577, -123.1207], "year": 2026, "currency": "CAD"}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    labels = {x["key"]: x["label"] for x in json.loads((VL / "data" / "web" / "summary.json").read_text())["groups"]}
    groups = groups_table(p, labels)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "tax_note": "the City's share of the tax notices", "budget": info, "cost_to_tax": k,
               "left_out": LEFT_OUT * 1e6, "left_out_note": "water, sewers, garbage and district energy (utility fees)",
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Vancouver: {len(p):,} lots, City tax ${p['tax'].sum() / 1e6:,.0f}M; budget spread ${info['total'] / 1e6:,.0f}M "
          f"(streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, ${r['net'] / 1e6:,.1f}M")


if __name__ == "__main__":
    build()
