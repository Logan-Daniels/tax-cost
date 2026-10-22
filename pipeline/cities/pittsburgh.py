"""Pittsburgh: every parcel's 2026 City real estate tax, its local assessed value (Allegheny County's assessments,
WPRDC) times the City's 8.06 mills (7.56 for the City and 0.5 for its parks tax; Pennsylvania's constitution requires
one rate for all real property), on the County's parcel outlines, against the City's 2024 General Fund operating
budget (the latest in the City's open data), spread as in DECISIONS.md.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.pittsburgh
"""
from __future__ import annotations

import json
import time

import geopandas as gpd
import pandas as pd
import pyogrio
import requests

from ..common import RAW, TOWER_STOREYS, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "pittsburgh", 32617  # WGS 84 / UTM zone 17N
DIR = RAW / SLUG
MILLS = 8.06
CLASS = {"houses": "houses", "apartments": "multi", "condos": "multi", "commercial": "commercial", "industrial": "industrial",
         "vacant": "vacant", "exempt": "public", "other": "other"}
LABELS = {"houses": "Houses, rowhouses and two- and three-family homes", "apartments": "Apartment buildings", "condos": "Condominiums",
          "commercial": "Commercial and offices", "industrial": "Industrial", "vacant": "Vacant land",
          "exempt": "Exempt (public, institutional, nonprofit)", "other": "Utilities and other"}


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
    d = pd.read_csv(DIR / "operating_2024.csv", dtype=str)
    d["Amount"] = pd.to_numeric(d["Amount"], errors="coerce").fillna(0)
    e = d[d["Type"] == "Expenditures"]
    dept = e.groupby("Department")["Amount"].sum()
    streets = sum(dept.get(k, 0) for k in ("DEPARTMENT OF PUBLIC WORKS - BUREAU OF OPERATIONS", "DEPARTMENT OF PUBLIC WORKS - BUREAU OF ENVIRONMENTAL SERVICES",
                                           "DEPARTMENT OF MOBILITY AND INFRASTRUCTURE"))
    fin = e[e["Department"].str.contains("FINANCE", na=False)]
    debt = fin[fin["Account Description"].str.strip().isin(["Principal", "Interest Expense-Bonds"])]["Amount"].sum()
    every = dept.get("DEPARTMENT OF PARKS AND RECREATION", 0) + debt
    return {"total": float(dept.sum()), "streets": float(streets), "every_lot": float(every), "debt": float(debt)}


def lots() -> tuple[gpd.GeoDataFrame, dict]:
    a = pd.read_csv(DIR / "assessments.csv", dtype=str, usecols=["PARID", "MUNICODE", "TAXCODE", "CLASSDESC", "USEDESC", "LOCALLAND",
                                                                  "LOCALBUILDING", "LOCALTOTAL", "FAIRMARKETTOTAL", "FAIRMARKETLAND", "STORIES"])
    a = a[a["MUNICODE"].astype(str).str.zfill(3).between("101", "132")].copy()
    num = lambda c: pd.to_numeric(a[c], errors="coerce").fillna(0)  # noqa: E731
    a["tax"] = (num("LOCALTOTAL") * MILLS / 1000).where(a["TAXCODE"] == "T", 0.0)
    a["value"], a["land"], a["built"] = num("FAIRMARKETTOTAL"), num("FAIRMARKETLAND"), num("LOCALBUILDING") > 0
    a["storeys"] = num("STORIES")
    a["group"] = [group(c, u) for c, u in zip(a["CLASSDESC"], a["USEDESC"])]
    g = pyogrio.read_dataframe(DIR / "parcels_county.geojson", columns=["PIN"])
    g = g[g["PIN"].isin(set(a["PARID"]))].to_crs(CRS)
    p = g.merge(a, left_on="PIN", right_on="PARID", how="inner")
    p["key"] = p.geometry.normalize().to_wkb(hex=True)
    n = p.groupby("key")["PIN"].transform("size")
    p.loc[(n > 1) & p["group"].eq("houses"), "group"] = "condos"
    agg = p.groupby("key").agg(tax=("tax", "sum"), value=("value", "sum"), land=("land", "max"), built=("built", "any"), storeys=("storeys", "max"),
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
    cost, info = spread(p, streets(gpd.GeoSeries(p.geometry, crs=CRS).to_crs(4326).total_bounds), spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p.loc[p["cls"].eq("multi") & (p["storeys"] >= TOWER_STOREYS), "cls"] = "tower"  # the map's mid- and high-rise apartments
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Pittsburgh", "country": "United States", "centre": [40.4406, -79.9959], "year": 2026, "currency": "USD", "heights": bool((g["u"] == "r").any())  # the assessments give storeys for houses, not apartment buildings}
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
          f"{len(p):,} lots; 2024 General Fund ${b['total'] / 1e6:,.0f}M (streets ${b['streets'] / 1e6:,.0f}M, every lot ${b['every_lot'] / 1e6:,.0f}M "
          f"incl. debt ${b['debt'] / 1e6:,.0f}M); streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed; cost to tax {k:.3f}; "
          f"{len(g):,} squares, {summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
