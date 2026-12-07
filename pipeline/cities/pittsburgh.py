"""Pittsburgh: every parcel's 2026 City real estate tax, its local assessed value (Allegheny County's assessments,
WPRDC) times the City's general rate for 2026, 9.67 mills (raised from 8.06 by the Council in December 2025;
Pennsylvania's constitution requires one rate for all real property), on the County's parcel outlines, against the
City's 2026 General Fund as adopted and amended, spread as in DECISIONS.md. The parks tax (0.5 mills) and the library
tax (0.25 mills) go to their own funds, not the General Fund, and are left out like their spending.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.pittsburgh
"""
from __future__ import annotations

import json
import time

import geopandas as gpd
import pandas as pd
import pyogrio
import requests

from ..common import classify, census_blocks, census_homes, RAW, TOWER_STOREYS, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "pittsburgh", 32617  # WGS 84 / UTM zone 17N
DIR = RAW / SLUG
MILLS = 9.67  # the general rate for 2026 (8.06 from 2015 to 2025)
CLASS = {"houses": "houses", "apartments": "multi", "condos": "multi", "commercial": "commercial", "industrial": "industrial",
         "vacant": "vacant", "exempt": "public", "other": "other"}
LABELS = {"houses": "Houses, rowhouses and two- and three-family homes", "apartments": "Apartment buildings", "condos": "Condominiums",
          "commercial": "Commercial and offices", "industrial": "Industrial", "vacant": "Vacant land",
          "exempt": "Exempt (public, institutional, nonprofit)", "other": "Utilities and other"}



_blocks = None


def BLOCKS():
    global _blocks
    if _blocks is None:
        _blocks = census_blocks("42", ('003',), CRS)
    return _blocks

def group(cls: str, use: str) -> str:
    c, u = str(cls or "").upper(), str(use or "").upper()
    if c == "GOVERNMENT":
        return "exempt"
    if "VACANT" in u:
        return "vacant"
    if "CONDO" in u:
        return "condos"
    if "APART" in u:
        return "apartments"
    if c == "RESIDENTIAL":
        return "houses"
    if c == "INDUSTRIAL":
        return "industrial"
    if c == "COMMERCIAL":
        return "commercial"
    return "other"


def budget() -> dict:
    """The 2026 General Fund as adopted and amended (April 2026), by department, from the City's Quarterly Financial and
    Performance Report for the second quarter of 2026 (the adopted budget column): $721.5 million in all; Public Works'
    operations ($28.9 million) and environmental services ($20.0 million) and Mobility and Infrastructure ($15.3
    million) along the streets; Parks and Recreation ($7.5 million) and debt service ($78.3 million, principal and
    interest, in Finance) over all lots; the rest, pensions and benefits included, over taxed lots with buildings."""
    total, operations, environment, mobility, parks, debt = 721_521_858, 28_903_104, 19_957_803, 15_342_236, 7_509_981, 78_311_662
    return {"total": float(total), "streets": float(operations + environment + mobility), "every_lot": float(parks + debt), "debt": float(debt)}


def lots() -> tuple[gpd.GeoDataFrame, dict]:
    a = pd.read_csv(DIR / "assessments.csv", dtype=str, usecols=["PARID", "MUNICODE", "TAXCODE", "CLASSDESC", "USEDESC", "LOCALLAND",
                                                                  "LOCALBUILDING", "LOCALTOTAL", "FAIRMARKETTOTAL", "FAIRMARKETLAND", "STORIES"])
    a = a[a["MUNICODE"].astype(str).str.zfill(3).between("101", "132")].copy()
    num = lambda c: pd.to_numeric(a[c], errors="coerce").fillna(0)  # noqa: E731
    a["tax"] = (num("LOCALTOTAL") * MILLS / 1000).where(a["TAXCODE"] == "T", 0.0)
    a["value"], a["land"], a["built"] = num("FAIRMARKETTOTAL"), num("FAIRMARKETLAND"), num("LOCALBUILDING") > 0
    a["storeys"] = num("STORIES")
    a["group"] = [group(c, u) for c, u in zip(a["CLASSDESC"], a["USEDESC"])]
    a["desc"] = a["USEDESC"].fillna("").astype(str) + " | " + a["CLASSDESC"].fillna("").astype(str)  # the county's use, in words
    g = pyogrio.read_dataframe(DIR / "parcels_county.geojson", columns=["PIN"])
    g = g[g["PIN"].isin(set(a["PARID"]))].to_crs(CRS)
    p = g.merge(a, left_on="PIN", right_on="PARID", how="inner")
    p["key"] = p.geometry.normalize().to_wkb(hex=True)
    n = p.groupby("key")["PIN"].transform("size")
    p.loc[(n > 1) & p["group"].eq("houses"), "group"] = "condos"
    agg = p.groupby("key").agg(desc=("desc", "first"), tax=("tax", "sum"), value=("value", "sum"), land=("land", "max"), built=("built", "any"), storeys=("storeys", "max"),
                               group=("group", lambda s: "condos" if (s == "condos").any() else s.mode().iat[0]))
    p = gpd.GeoDataFrame(agg, geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS).reset_index(drop=True)
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    p.loc[p["tax"] <= 0, "group"] = "exempt"
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & (p["group"] != "vacant")
    placed = float(p["tax"].sum() / a["tax"].sum() * 100)
    return p, {"parcels": int(len(a)), "lots": int(len(p)), "placed_tax_pct": placed, "city_tax_roll": float(a["tax"].sum())}


def streets(bounds) -> gpd.GeoSeries:
    f = DIR / "osm_roads.geojson"
    if not f.exists():
        w, s_, e, n = bounds
        q = ('[out:json][timeout:300];area["name"="Pittsburgh"]["boundary"="administrative"]["admin_level"="8"]->.a;'
             'way(area.a)["highway"~"^(primary|secondary|tertiary|unclassified|residential|living_street|service)$"]'
             f'({s_:.4f},{w:.4f},{n:.4f},{e:.4f});out geom;')
        for attempt, url in enumerate(["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
                                       "https://overpass.private.coffee/api/interpreter", "https://overpass-api.de/api/interpreter"]):
            try:
                r = requests.post(url, data={"data": q}, timeout=600, headers={"User-Agent": "tax-cost research (logan-daniels.com)"})
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(20)
        feats = [{"type": "Feature", "properties": {"highway": el["tags"].get("highway")},
                  "geometry": {"type": "LineString", "coordinates": [[pt["lon"], pt["lat"]] for pt in el["geometry"]]}}
                 for el in r.json()["elements"] if el.get("type") == "way" and len(el.get("geometry", [])) > 1]
        f.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return gpd.read_file(f).to_crs(CRS).geometry


def build() -> None:
    p, roll = lots()
    b = budget()
    spend = {"streets": b["streets"], "every_lot": b["every_lot"], "taxed_lot": b["total"] - b["streets"] - b["every_lot"]}
    p["homes"] = census_homes(p, BLOCKS())  # 2020 census housing units by block (common.census_homes)
    cost, info = spread(p, streets(gpd.GeoSeries(p.geometry, crs=CRS).to_crs(4326).total_bounds), spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=False)  # subgroups; transport and utilities to other
    p.loc[p["cls"].eq("multi") & (p["storeys"] >= TOWER_STOREYS), "cls"] = "tower"  # the map's mid- and high-rise apartments
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    # heights: the assessments give storeys for houses, not apartment buildings, so only a few squares take the colour
    meta = {"slug": SLUG, "name": "Pittsburgh", "country": "United States", "centre": [40.4406, -79.9959], "year": 2026, "currency": "USD", "heights": bool((g["u"] == "r").any())}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": {**info, **b}, "cost_to_tax": k, "left_out": 0.0,
               "left_out_note": "the schools, the County and the water and sewer authority levy their own taxes or rates", "roll": roll,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Pittsburgh: {roll['parcels']:,} parcels, {roll['placed_tax_pct']:.1f}% of the ${roll['city_tax_roll'] / 1e6:,.0f}M City tax placed on "
          f"{len(p):,} lots; 2026 General Fund ${b['total'] / 1e6:,.0f}M (streets ${b['streets'] / 1e6:,.0f}M, every lot ${b['every_lot'] / 1e6:,.0f}M "
          f"incl. debt ${b['debt'] / 1e6:,.0f}M); streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed; cost to tax {k:.3f}; "
          f"{len(g):,} squares, {summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
