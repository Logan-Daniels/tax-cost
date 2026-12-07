"""Milwaukee: every parcel's share of the City's 2026 property tax levy ($336.8 million; Wisconsin's constitution
requires uniform taxation, so the City's tax follows each parcel's assessed value), from the City's ParcelPolygonTax
file (condominium units drawn as stacked copies of their building's lot are grouped by outline), against the City's
2026 tax-levy-supported spending, spread as in DECISIONS.md.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.milwaukee
"""
from __future__ import annotations

import re

import json
import time

import geopandas as gpd
import pandas as pd
import requests

from ..common import classify, RAW, TOWER_STOREYS, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "milwaukee", 32616  # WGS 84 / UTM zone 16N
DIR = RAW / SLUG
CITY_TAX = 336.8e6  # the adopted 2026 levy (the proposal's $333.9 million plus the Council's amendments)
# 2026 executive budget summary (Budget and Management Division, 3 October 2025): General City Purposes $810.7 million,
# by department Police 36.4%, Public Works 19.5%, Fire 19.4%, administration 9.0%, Library 3.9%, Emergency
# Communications 3.2%, Neighborhood Services 3.0%, Health 2.7%, other 2.9%; of the $333.9 million levy, 32.2% for capital
# and debt service and 23.0% for pensions. Public Works (streets, sanitation, forestry, snow) along the streets; the
# levy's capital and debt service over all lots (Milwaukee's large parks are the County's); the rest of General City
# Purposes and the levy's pensions over taxed lots with buildings. The water works and sewer maintenance are enterprises.
GCP = 810.7
STREETS_COST = GCP * 0.195
EVERY_LOT = 333.9 * 0.322
TAXED_LOT = GCP - STREETS_COST + 333.9 * 0.230
CLASS = {"houses": "houses", "apartments": "multi", "condos": "multi", "commercial": "commercial", "industrial": "industrial",
         "vacant": "vacant", "exempt": "public", "other": "other"}
LABELS = {"houses": "Houses and duplexes", "apartments": "Apartment buildings", "condos": "Condominiums",
          "commercial": "Commercial, offices and mixed use", "industrial": "Industrial", "vacant": "Vacant land",
          "exempt": "Exempt (public, institutional, nonprofit, parks)", "other": "Transport, utilities and other"}


def group(code) -> str:
    try:
        c = int(code)
    except (TypeError, ValueError):
        return "other"
    if c in (8810, 8820, 8800, 7778):
        return "houses"
    if c == 8811:
        return "condos"
    if c in (8830, 7021, 7022, 6513, 8890):
        return "apartments"
    if c in (8880, 8885, 8850, 9850, 8888):
        return "vacant"
    if c in (8860, 8870, 8871) or 9100 <= c < 9900:
        return "exempt"
    if 2000 <= c < 4000:
        return "industrial"
    if 4000 <= c < 5000:
        return "other"
    if c in (8899, 9911, 9999, 9960) or 5000 <= c < 8800:
        return "commercial"
    return "other"


def lots() -> tuple[gpd.GeoDataFrame, dict]:
    p = gpd.read_file(DIR / "ppt" / "ParcelPolygonTax.shp", columns=["Taxkey", "FK_LandUse", "AssessValu", "TotalLandV", "AssessExem",
                                                                      "BLDG_AREA", "NumberOfBu", "NR_STORIES", "InactiveFl"])
    p = p[p["InactiveFl"].fillna(0) == 0].to_crs(CRS)
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    p["assessed"], p["land"] = num("AssessValu"), num("TotalLandV")
    p["value"] = p["assessed"] + num("AssessExem")
    p["built"] = (num("BLDG_AREA") > 0) | (num("NumberOfBu") > 0)
    p["storeys"] = num("NR_STORIES")
    p["group"] = p["FK_LandUse"].map(group)
    raw = (DIR / "landusecode.csv").read_text(errors="ignore").replace("\r", "\n")  # old Mac line endings
    codes = dict(re.findall(r'"(\d+)","([^"]*)"', raw))
    p["desc"] = p["FK_LandUse"].astype(str).str.replace(r"\.0$", "", regex=True).map(codes).fillna("")
    # density: building area (square feet to m²), and dwelling units from the Master Property File (MPROP), on
    # residential land uses only (its NR_UNITS also counts hotel rooms, storage units and the like)
    p["floor"] = num("BLDG_AREA") * 0.092903
    mp = pd.read_csv(DIR / "mprop.csv", dtype=str, usecols=["TAXKEY", "NR_UNITS", "LAND_USE"])
    mp = mp[pd.to_numeric(mp["LAND_USE"], errors="coerce").between(8810, 8899)]
    units = pd.to_numeric(mp["NR_UNITS"], errors="coerce").fillna(0).groupby(mp["TAXKEY"].str.zfill(10)).sum()
    p["homes"] = p["Taxkey"].astype(str).str.zfill(10).map(units).fillna(0)
    p["key"] = p.geometry.normalize().to_wkb(hex=True)
    agg = p.groupby("key").agg(desc=("desc", "first"), assessed=("assessed", "sum"), value=("value", "sum"), land=("land", "max"), built=("built", "any"), storeys=("storeys", "max"),
                               homes=("homes", "sum"), floor=("floor", "sum"),
                               group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    p = gpd.GeoDataFrame(agg, geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS).reset_index(drop=True)
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    p["tax"] = p["assessed"] * CITY_TAX / p["assessed"].sum()
    p.loc[p["tax"] <= 0, "group"] = "exempt"
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & (p["group"] != "vacant")
    return p, {"lots": int(len(p)), "assessed": float(p["assessed"].sum())}


def streets(bounds) -> gpd.GeoSeries:
    f = DIR / "osm_roads.geojson"
    if not f.exists():
        w, s_, e, n = bounds
        q = ('[out:json][timeout:300];area["name"="Milwaukee"]["boundary"="administrative"]["admin_level"="8"]->.a;'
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
    spend = {"streets": STREETS_COST * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": TAXED_LOT * 1e6}
    cost, info = spread(p, streets(gpd.GeoSeries(p.geometry, crs=CRS).to_crs(4326).total_bounds), spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
    p.loc[p["cls"].eq("multi") & (p["storeys"] >= TOWER_STOREYS), "cls"] = "tower"  # the map's mid- and high-rise apartments
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Milwaukee", "country": "United States", "centre": [43.0389, -87.9065], "year": 2026, "currency": "USD", "heights": True}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "left_out_note": "the water works and sewer maintenance are enterprises; the schools and the County levy their own taxes", "roll": roll,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Milwaukee: {len(p):,} lots, City tax ${p['tax'].sum() / 1e6:,.0f}M; budget spread ${info['total'] / 1e6:,.0f}M "
          f"(streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
