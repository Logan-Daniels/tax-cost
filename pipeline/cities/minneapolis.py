"""Minneapolis: every parcel's share of the City's and the Park and Recreation Board's 2026 property tax levy, against
what that levy pays for, spread as in DECISIONS.md.

Minnesota taxes each property's net tax capacity, its market value times a class rate (homesteads 1% to 1.25%,
apartments 1.25%, commercial and industrial 1.5% to 2%), at each local government's rate, so the City's tax falls on
each parcel in proportion to its tax capacity. Each taxable parcel's share of the City's tax capacity (the
Metropolitan Council's regional parcel layer, Hennepin County's values) is scaled to the 2026 levy for the City and the
Park Board, about $540 million (the 2025 levy, $500 million, raised about 8%); the commercial-industrial pool shared
across the region (fiscal disparities) isn't modelled.

Costs: the City's own breakdown of where its property tax goes in 2026 (for the median home's $2,272: general
government $655, police $500, parks $393, capital and debt $271, fire $210, public works $165, pensions $57): public
works along the streets; parks and capital and debt over all lots; general government, police, fire and pensions over
taxed lots with buildings. That is the tax-supported share of each service rather than its gross budget, which is
what this study's other cities spread after scaling. Homes come from the 2020 census blocks.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.metc_fetch Minneapolis 3 minneapolis   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.minneapolis
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import classify, RAW, WEB, census_blocks, census_homes, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "minneapolis", 32615  # WGS 84 / UTM zone 15N
DIR = RAW / SLUG
LEVY = 540e6
SHARES = {"streets": 165, "every_lot": 393 + 271, "taxed_lot": 655 + 500 + 210 + 57}
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_27053_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
LABELS = {"houses": "Houses, duplexes, triplexes and townhouses", "condos": "Condominiums and co-operatives", "apartments": "Apartment buildings",
          "commercial": "Commercial", "industrial": "Industrial", "exempt": "Exempt and public land", "vacant": "Vacant land", "other": "Railways, utilities and other"}
CLASS = {"houses": "houses", "condos": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial", "exempt": "public",
         "vacant": "vacant", "other": "other"}


def group(u: str) -> str:
    u = str(u)
    if u.startswith("Vacant"):
        return "vacant"
    if u.startswith(("Condo", "Cooperative")):
        return "condos"
    if u.startswith(("Apartment", "Housing - Low Income")):
        return "apartments"
    if u.startswith(("Residential", "Double Bungalow", "Triplex", "Townhouse", "Disabled")):
        return "houses"
    if u.startswith("Commercial"):
        return "commercial"
    if u.startswith("Industrial"):
        return "industrial"
    return "other"


def lots() -> gpd.GeoDataFrame:
    p = gpd.read_parquet(DIR / "parcels.parquet").to_crs(CRS)
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    p["value"], p["land"], p["ntc"] = num("EMV_TOTAL"), num("EMV_LAND"), num("TAX_CAPAC")
    p["built"] = num("EMV_BLDG") > 0
    p["group"] = p["USECLASS1"].map(group)
    p["desc"] = p["USECLASS1"].fillna("").astype(str)
    exempt = p["TAX_EXEMPT"].astype(str).eq("Y")
    p.loc[exempt, "group"] = "exempt"
    p.loc[exempt, "ntc"] = 0.0
    p["key"] = p.geometry.normalize().to_wkb(hex=True)  # condominium units stacked on their building's outline
    agg = p.groupby("key").agg(desc=("desc", "first"), value=("value", "sum"), land=("land", "max"), ntc=("ntc", "sum"), built=("built", "any"),
                               group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    out = gpd.GeoDataFrame(agg.reset_index(drop=True), geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    out = out[out.geometry.area > 0].reset_index(drop=True)
    out["tax"] = out["ntc"] * LEVY / out["ntc"].sum()
    out.loc[(out["tax"] <= 0) & ~out["group"].isin(["vacant", "other"]), "group"] = "exempt"
    return out


def streets() -> gpd.GeoSeries:
    f = DIR / "tl_roads_27053.zip"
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
    p["homes"] = census_homes(p, census_blocks("27", ("053",), CRS))
    total = sum(SHARES.values())
    spend = {k: LEVY * v / total for k, v in SHARES.items()}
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
    meta = {"slug": SLUG, "name": "Minneapolis", "country": "United States", "centre": [44.98, -93.27], "year": 2026, "currency": "USD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Minneapolis: tax ${summary['tax_total'] / 1e6:,.0f}M on {len(p):,} lots; streets {info['street_km']:,.0f} km ({info['placed_pct']:.1f}% placed); "
          f"{len(g):,} squares, {summary['cells_surplus']:,} above zero; homes {p['homes'].sum():,.0f}")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
