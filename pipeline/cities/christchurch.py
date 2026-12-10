"""Christchurch: every rating unit's Christchurch City Council general rates for 2026/27 against the services those rates
pay for, spread as in DECISIONS.md.

New Zealand councils rate capital value. Christchurch's general rate is set by differential category (the Council's
2026/27 rates resolution, CAPL/2026/00006): 0.277262 cents per dollar of capital value for standard (residential)
property, twice that for business, three-quarters of it for remote rural land; plus a uniform annual general charge of
$213 per separately used or inhabited part. Rates include GST, so the Council's share is the rate less 15%. Water,
wastewater, land drainage and waste are paid by targeted rates of their own and are left out, as water utilities are
elsewhere; so are their activities' costs.

Costs: the Annual Plan 2026/27's operating expenditure by group of activities (Note 1 to the Financial Overview: accrual
costs, with depreciation, which in New Zealand is how rates fund renewals, and allocated interest): Transport along the
streets; Parks, Heritage and Coastal Environment over every lot; Communities and Citizens, Economic Development,
Governance, Regulatory and Compliance, Strategic Planning and Policy and Corporate over taxed lots with buildings.
Housing is paid by rents and left out.

Lots: the Council's rating units (christchurch_fetch: RevaluationRatingUnit, with outlines; no owner fields). Units drawn
as copies of one outline (unit titles) count once. Homes: one a residential unit; a multi-unit residential unit counts
as two, the fewest it holds (the open data gives no dwelling counts).

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.christchurch
"""
from __future__ import annotations

import glob
import re
import subprocess

import geopandas as gpd
import numpy as np
import pandas as pd

from ..common import RAW, WEB, classify, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "christchurch", 2193  # NZGD2000 / New Zealand Transverse Mercator
DIR = RAW / SLUG
GST = 1.15
RATE = {"STANDARD": 0.277262 / 100, "BUSINESS": 0.554524 / 100, "RURAL": 0.207947 / 100}
UAGC = 213.00
COSTS = {"Transport": 223_316_000, "Parks, Heritage and Coastal Environment": 118_303_000, "Communities & Citizens": 237_479_000,
         "Economic Development": 16_558_000, "Governance": 20_000_000, "Regulatory & Compliance": 81_727_000,
         "Strategic Planning & Policy": 22_176_000, "Corporate": 135_312_000}
STREETS, PARKS = COSTS["Transport"], COSTS["Parks, Heritage and Coastal Environment"]
TOTAL = sum(COSTS.values())
LABELS = {"houses": "Houses", "plexes": "Flats and multi-unit homes", "commercial": "Commercial", "industrial": "Industrial",
          "exempt": "Non-rateable and public land", "vacant": "Vacant land", "farm": "Farms and lifestyle blocks", "other": "Transport, utilities and other"}
CLASS = {"houses": "houses", "plexes": "multi", "commercial": "commercial", "industrial": "industrial", "exempt": "public",
         "vacant": "vacant", "farm": "other", "other": "other"}


def group_of(use: str) -> str:
    u = str(use).upper()
    head = u.split(" - ")[0].strip()
    if "VACANT" in u and head in ("RESIDENTIAL", "COMMERCIAL", "INDUSTRIAL", "LIFESTYLE", "MULTI-USE AT PRIMARY LEVEL"):
        return "vacant"
    if head == "RESIDENTIAL":
        if "MULTI-UNIT" in u:
            return "plexes"
        if re.search(r"PUBLIC COMMUNAL|SPECIAL ACCOMMODATION", u):
            return "commercial"  # rest homes, hostels and the like
        if "CAR PARKING" in u:
            return "other"
        return "houses"
    if head == "LIFESTYLE":
        return "houses"
    if head in ("COMMERCIAL", "MULTI-USE AT PRIMARY LEVEL"):
        return "commercial"
    if head == "INDUSTRIAL":
        return "industrial"
    if head in ("RURAL INDUSTRY", "PRIMARY INDUSTRY", "FORESTRY", "MINING"):
        return "farm"
    if head in ("UTILITY SERVICES", "TRANSPORT"):
        return "other"
    if head in ("RECREATIONAL", "COMMUNITY SERVICES"):
        return "exempt"  # parks, reserves, schools, churches, halls: rated ones become their own class below
    return "other"


def homes_of(use: str, group: str) -> float:
    if group == "plexes":
        return 2.0
    return 1.0 if group == "houses" and "VACANT" not in str(use).upper() else 0.0


def lots() -> gpd.GeoDataFrame:
    p = pd.concat([gpd.read_parquet(f) for f in sorted(glob.glob(str(DIR / "units" / "part_*.parquet")))], ignore_index=True)
    p = gpd.GeoDataFrame(p, geometry="geometry", crs=4326).to_crs(CRS)
    p = p[p.geometry.notna() & ~p.geometry.is_empty].drop_duplicates("RatingUnitID").copy()
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0.0)  # noqa: E731
    cv = num("CurrentCapitalValue")
    p["value"], p["land"] = cv, num("CurrentLandValue")
    p["built"] = num("CurrentImprovementValue") > 0
    cat = p["PropertyDifferentialCategory"].fillna("RESIDENTIAL").astype(str).str.upper().str.strip()
    rate = cat.map({"RESIDENTIAL": RATE["STANDARD"], "CONTIGUOUS RU": RATE["STANDARD"], "BUSINESS": RATE["BUSINESS"], "RURAL": RATE["RURAL"]}).fillna(RATE["STANDARD"])
    rateable = cat.ne("NON-RATEABLE")
    use = p["LandUseDescription"].fillna("").astype(str)
    p["group"] = use.map(group_of)
    p["homes"] = [homes_of(u, g) for u, g in zip(use, p["group"])]
    suip = np.maximum(1.0, p["homes"])  # the uniform charge is per separately used or inhabited part: a home each, at least one
    p["tax"] = np.where(rateable, (cv * rate + UAGC * suip) / GST, 0.0)
    p["desc"] = use + " | " + cat
    p.loc[p["group"].eq("exempt") & rateable & (p["tax"] > 0), "group"] = "other"  # rated clubs, private schools and the like
    p.loc[~rateable & ~p["group"].isin(["other"]), "group"] = "exempt"
    p.loc[p["group"].isin(["commercial", "industrial"]) & ~p["built"], "group"] = "vacant"
    p["floor"] = 0.0
    p["geometry"] = p.geometry.make_valid().buffer(0)
    return p[p.geometry.area > 0].reset_index(drop=True)[["RatingUnitID", "tax", "value", "land", "built", "desc", "group", "homes", "floor", "geometry"]]


def streets(bounds4326) -> gpd.GeoSeries:
    """Roads from OpenStreetMap (Geofabrik's New Zealand extract): the area cut out, roads kept, exported with osmium."""
    out = DIR / "roads.geojson"
    if not out.exists():
        x0, y0, x1, y1 = bounds4326
        cut, rd = DIR / "chc.osm.pbf", DIR / "chc-roads.osm.pbf"
        subprocess.run(["osmium", "extract", "-b", f"{x0},{y0},{x1},{y1}", str(DIR / "nz-latest.osm.pbf"), "-o", str(cut), "--overwrite"], check=True)
        subprocess.run(["osmium", "tags-filter", str(cut), "w/highway=motorway,trunk,primary,secondary,tertiary,unclassified,residential,living_street,"
                        "motorway_link,trunk_link,primary_link,secondary_link,tertiary_link", "-o", str(rd), "--overwrite"], check=True)
        subprocess.run(["osmium", "export", str(rd), "--geometry-types=linestring", "-o", str(out), "--overwrite"], check=True)
    return gpd.read_file(out).to_crs(CRS).geometry


def build() -> None:
    p = lots()
    ctr = p.geometry.centroid  # units drawn as copies of one outline count once
    p["key"] = ((ctr.x / 2).round().astype("int64").astype(str) + "_" + (ctr.y / 2).round().astype("int64").astype(str) + "_"
                + (np.log(p.geometry.area.clip(lower=1)) * 100).round().astype("int64").astype(str))
    rank = {"exempt": 0, "other": 1, "farm": 2, "vacant": 3, "industrial": 4, "commercial": 5, "houses": 6, "plexes": 7}
    a = p.sort_values("value", ascending=False).groupby("key").agg(
        tax=("tax", "sum"), value=("value", "sum"), land=("land", "sum"), built=("built", "any"), homes=("homes", "sum"), floor=("floor", "sum"),
        desc=("desc", "first"), group=("group", lambda s: max(s, key=lambda x: rank.get(x, 1)) if (s != "exempt").any() else "exempt"))
    p = gpd.GeoDataFrame(a.reset_index(), geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(a.index).values, crs=CRS)
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & ~p["group"].isin(["vacant", "farm"])
    spend = {"streets": float(STREETS), "every_lot": float(PARKS), "taxed_lot": float(TOTAL - STREETS - PARKS)}
    rd = streets(p.to_crs(4326).total_bounds)
    x0, y0, x1, y1 = p.total_bounds
    rd = gpd.clip(gpd.GeoSeries(rd, crs=CRS).cx[x0 - 100:x1 + 100, y0 - 100:y1 + 100], p.geometry.buffer(60).union_all().simplify(20))
    cost, info = spread(p, rd, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=True)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Christchurch", "country": "New Zealand", "centre": [-43.53, 172.64], "year": 2026, "currency": "NZD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Christchurch: rates ${summary['tax_total'] / 1e6:,.1f}M on {len(p):,} lots; costs ${info['total'] / 1e6:,.0f}M; cost to tax {k:.3f}; "
          f"{len(g):,} squares, {summary['cells_surplus']:,} above zero; homes {p['homes'].sum():,.0f}")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, rates ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
