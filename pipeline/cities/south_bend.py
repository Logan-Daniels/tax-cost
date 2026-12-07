"""South Bend: every parcel's share of the City's property tax payable in 2026, against the City's 2026 certified budget
for its property-tax-supported funds, spread as in DECISIONS.md. Built to test Urban3's South Bend finding (that
low-density single-family housing rarely pays for its infrastructure and dense infill does) with this study's method.

The tax: each parcel's net tax payable in 2026 (the City's parcel layer, after Indiana's circuit-breaker caps, which
cut every taxing unit's collections in proportion to its rate), times the City's share of its district's rate: the
Department of Local Government Finance's 2026 budget order certifies the South Bend Civil City at $2.6802 per $100 in
every district, against district totals of $4.9445 (Portage), $4.8274 (Centre), $4.8273 (German), $4.8423 (Clay) and
$4.4033 (Penn).

Costs: the same budget order's certified 2026 budgets for the City's funds with a property tax levy: the General Fund
($108.5 million) over taxed lots with buildings; Park and Recreation, the park bond and the cumulative capital funds
over all lots. The Motor Vehicle Highway and Local Road and Street funds (the street department) and the police and
fire pension funds are paid for by state distributions, not the property tax, and are left out, as Detroit's and
Philadelphia's gas-tax street funds are. Tax increment financing districts are not separated out.

Groups from Indiana's property class codes; homes from the 2020 census blocks.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.south_bend_fetch   # once (writes data/raw/south-bend/parcels.parquet)
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.south_bend
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..luc_codes import LUC
from ..common import classify, RAW, WEB, census_blocks, census_homes, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "south-bend", 32616  # WGS 84 / UTM zone 16N
DIR = RAW / SLUG
CITY_RATE = 2.6802
DISTRICT = {"South Bend - Portage": 4.9445, "SB Portage": 4.9445, "South Bend - Centre": 4.8274, "South Bend - German": 4.8273,
            "South Bend - Clay": 4.8423, "SB Clay": 4.8423, "South Bend - Penn": 4.4033}
GENERAL = 108.537364
EVERY_LOT = 21.992211 + 1.173393 + 0.5 + 0.075  # Park and Recreation, park bond, cumulative capital funds
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_18141_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
LABELS = {"houses": "Houses (one to three families)", "condos": "Condominiums", "apartments": "Apartment buildings (four units or more)",
          "commercial": "Commercial", "industrial": "Industrial", "exempt": "Exempt and public land", "vacant": "Vacant land", "farm": "Farms",
          "other": "Utilities and other"}
CLASS = {"houses": "houses", "condos": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial", "exempt": "public",
         "vacant": "vacant", "farm": "other", "other": "other"}


def group(code) -> str:
    c = pd.to_numeric(str(code)[:3], errors="coerce")
    if np.isnan(c):
        return "other"
    c = int(c)
    if c in (300, 400, 500, 501, 502):
        return "vacant"
    if 550 <= c <= 552:
        return "condos"
    if 500 <= c <= 599:
        return "houses"
    if 401 <= c <= 403:
        return "apartments"
    if 400 <= c <= 499:
        return "commercial"
    if 300 <= c <= 399:
        return "industrial"
    if 100 <= c <= 199:
        return "farm"
    if 600 <= c <= 699:
        return "exempt"
    return "other"


def lots() -> gpd.GeoDataFrame:
    p = gpd.read_parquet(DIR / "parcels.parquet").to_crs(CRS)
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    p["land"], p["value"] = num("REALLANDVA"), num("REALLANDVA") + num("REALIMPROV")
    p["built"] = num("REALIMPROV") > 0
    p["group"] = p["CLASSCODE"].map(group)
    p["desc"] = p["CLASSCODE"].map(lambda c: LUC.get(str(c).strip()[:3], ""))  # the standard class code in words
    share = p["TAXDIST"].astype(str).str.strip().map(DISTRICT).rdiv(CITY_RATE).fillna(0)
    p["tax"] = num("TNETTAX").clip(lower=0) * share
    p["key"] = p.geometry.normalize().to_wkb(hex=True)  # condominium units stacked on their building's outline
    agg = p.groupby("key").agg(desc=("desc", "first"), value=("value", "sum"), land=("land", "max"), tax=("tax", "sum"), built=("built", "any"),
                               group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    out = gpd.GeoDataFrame(agg.reset_index(drop=True), geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    out = out[out.geometry.area > 0].reset_index(drop=True)
    out.loc[(out["tax"] <= 0) & ~out["group"].isin(["vacant", "other"]), "group"] = "exempt"
    return out


def streets() -> gpd.GeoSeries:
    f = DIR / "tl_roads_18141.zip"
    if not f.exists():
        r = requests.get(TIGER, timeout=600, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        f.write_bytes(r.content)
    r = gpd.read_file(f"zip://{f}")
    return r[r["MTFCC"].isin(KEEP)].to_crs(CRS).geometry


def build() -> None:
    p = lots()
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & (p["group"] != "vacant")
    p["homes"] = census_homes(p, census_blocks("18", ("141",), CRS))
    spend = {"streets": 0.0, "every_lot": EVERY_LOT * 1e6, "taxed_lot": GENERAL * 1e6}
    rd = streets()
    x0, y0, x1, y1 = p.total_bounds
    rd = gpd.clip(gpd.GeoSeries(rd, crs=CRS).cx[x0 - 100:x1 + 100, y0 - 100:y1 + 100], p.geometry.buffer(60).union_all().simplify(20))
    cost, info = spread(p, rd, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=False)  # subgroups; transport and utilities to other
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "South Bend", "country": "United States", "centre": [41.68, -86.25], "year": 2026, "currency": "USD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"South Bend: City tax ${summary['tax_total'] / 1e6:,.1f}M on {len(p):,} lots; budget ${info['total'] / 1e6:,.0f}M; cost to tax {k:.3f}; "
          f"{len(g):,} squares, {summary['cells_surplus']:,} above zero; homes {p['homes'].sum():,.0f}")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
