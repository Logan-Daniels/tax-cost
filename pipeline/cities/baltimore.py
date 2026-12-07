"""Baltimore: every parcel's own City real property tax (`CITY_TAX` in the City's Real Property Information layer),
against the City's Fiscal 2027 General Fund by agency and service (the Fiscal 2027 Executive Summary), spread as in
DECISIONS.md. Baltimore is a city outside any
county, so its property tax is all its own.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.baltimore
"""
from __future__ import annotations

import re

import json
import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import pandas as pd
import requests

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "baltimore", 32618  # WGS 84 / UTM zone 18N
DIR = RAW / SLUG
LAYER = "https://geodata.baltimorecity.gov/egis/rest/services/CityView/Realproperty_OB/FeatureServer/0/query"
FIELDS = "BLOCKLOT,USEGROUP,ZONECODE,CURRLAND,CURRIMPR,FULLCASH,CITY_TAX,DWELUNIT,NO_IMPRV,YEAR_BUILD,STRUCTAREA"
# Fiscal 2027 General Fund, $ millions, from the Fiscal 2027 Executive Summary (data/raw/baltimore/
# fy2027_executive_summary.pdf): the total is the summary by fund's General Fund, $2,609.7 million (pages 14 and 200);
# the lines are the General rows of its service tables (pages 180-199, read by position and font into
# fy27_general_fund_by_agency.json). City Schools ($411.7 million) and Educational Grants ($10.4 million) are left out,
# as schools are elsewhere. Transportation ($162.1 million) and Public Works' solid waste services 660 to 664 ($126.3
# million: collection, recycling, street and alley cleaning; its water, wastewater and stormwater services are
# utilities paid by their own rates) along the streets; Recreation and Parks ($67.4 million) and debt service (general
# $85.5 million, TIF $35.1 million, conditional purchase agreements $1.8 million, the Convention Center Hotel $10.2
# million) over all lots; the rest over taxed lots with buildings. The service tables' General rows sum to more than
# the fund's total (they carry internal charges the summary nets out), so the rest is the official total less the
# named lines. (The Fiscal 2026 version summed a hand-built agency table to $2,617.5 million against a $2,457.8 million
# General Fund, so its share over buildings was too large.)
TOTAL = 2_609.66
LEFT_OUT = 411.67 + 10.40
STREETS_COST = 162.11 + 126.25
EVERY_LOT = 67.38 + 85.49 + 35.05 + 1.76 + 10.18
CLASS = {"houses": "houses", "apartments": "multi", "condos": "multi", "commercial": "commercial", "industrial": "industrial",
         "vacant": "vacant", "exempt": "public", "other": "other"}
LABELS = {"houses": "Rowhouses and houses", "apartments": "Apartment buildings", "condos": "Condominiums",
          "commercial": "Commercial and offices", "industrial": "Industrial", "vacant": "Vacant land",
          "exempt": "Exempt (public, institutional, nonprofit)", "other": "Utilities and other"}
GROUPS = {"R": "houses", "M": "apartments", "C": "commercial", "CC": "commercial", "CR": "commercial", "RC": "commercial",
          "I": "industrial", "U": "other", "E": "exempt", "EC": "exempt"}


def zone_words(z: str) -> str:
    """Baltimore's zoning districts in the words classify() reads."""
    z = str(z).upper()
    if z.startswith("MI"):
        return "port maritime industrial"
    if z.startswith("I-2"):
        return "heavy industry"
    if z.startswith(("I-1", "IMU", "BSC")):
        return "light manufacturing"
    if z.startswith("OS"):
        return "park open space"
    if z.startswith("EC"):
        return "college university campus"
    if z.startswith("H"):
        return "hospital campus"
    if z.startswith("OR"):
        return "office"
    if re.match(r"^C-\d", z):
        return "retail"
    return ""


def fetch() -> gpd.GeoDataFrame:
    f = DIR / "parcels.parquet"
    if f.exists():
        return gpd.read_parquet(f)
    DIR.mkdir(parents=True, exist_ok=True)
    total = requests.get(LAYER, timeout=120, params={"where": "1=1", "returnCountOnly": "true", "f": "json"}).json()["count"]

    def get(off):
        for attempt in range(8):
            try:
                r = requests.get(LAYER, timeout=240, params={"where": "1=1", "outFields": FIELDS, "outSR": 4326, "f": "geojson",
                                                              "orderByFields": "OBJECTID", "resultOffset": off, "resultRecordCount": 1000})
                r.raise_for_status()
                got = r.json().get("features")
                if got is None:
                    raise ValueError("no features")
                return got
            except Exception:
                time.sleep(4 * (attempt + 1))
        raise SystemExit(f"failed at offset {off}")

    with ThreadPoolExecutor(5) as ex:
        feats = [x for got in ex.map(get, range(0, total, 1000)) for x in got]
    g = gpd.GeoDataFrame.from_features(feats, crs=4326)
    g.to_parquet(f)
    return g


def lots() -> tuple[gpd.GeoDataFrame, dict]:
    p = fetch()
    p = p[p.geometry.notna()].to_crs(CRS)
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    p["tax"], p["land"] = num("CITY_TAX").clip(lower=0), num("CURRLAND")
    p["value"] = num("CURRLAND") + num("CURRIMPR")
    p["built"] = num("CURRIMPR") > 0
    p["group"] = p["USEGROUP"].astype(str).str.strip().map(GROUPS).fillna("other")
    p["desc"] = p["ZONECODE"].fillna("").astype(str).map(zone_words)
    p.loc[(p["group"] != "exempt") & ~p["built"] & (p["tax"] > 0), "group"] = "vacant"
    # dwelling units; no floor-area view: STRUCTAREA is missing for most exempt property (hospitals, universities,
    # government), so a floor-area ratio would show the institutions as nearly empty
    p["homes"] = num("DWELUNIT")
    # condominium units are drawn as copies of their building's lot, stacked: one lot per outline, the units summed
    p["key"] = p.geometry.normalize().to_wkb(hex=True)
    n = p.groupby("key")["BLOCKLOT"].transform("size")
    p.loc[(n > 1) & p["group"].eq("houses"), "group"] = "condos"
    agg = p.groupby("key").agg(desc=("desc", "first"), tax=("tax", "sum"), value=("value", "sum"), land=("land", "max"), built=("built", "any"), homes=("homes", "sum"),
                               group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    p = gpd.GeoDataFrame(agg, geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS).reset_index(drop=True)
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    p.loc[p["tax"] <= 0, "group"] = "exempt"
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & (p["group"] != "vacant")
    return p, {"lots": int(len(p)), "city_tax": float(p["tax"].sum())}


def streets(bounds) -> gpd.GeoSeries:
    f = DIR / "osm_roads.geojson"
    if not f.exists():
        w, s_, e, n = bounds
        q = ('[out:json][timeout:300];area["name"="Baltimore"]["boundary"="administrative"]->.a;'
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
    spend = {"streets": STREETS_COST * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TOTAL - LEFT_OUT - STREETS_COST - EVERY_LOT) * 1e6}
    cost, info = spread(p, streets(gpd.GeoSeries(p.geometry, crs=CRS).to_crs(4326).total_bounds), spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Baltimore", "country": "United States", "centre": [39.2904, -76.6122], "year": 2026, "currency": "USD"}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": LEFT_OUT * 1e6,
               "left_out_note": "the City's contribution to City Schools and its educational grants", "roll": roll,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Baltimore: {len(p):,} lots, City tax ${p['tax'].sum() / 1e6:,.0f}M; budget spread ${info['total'] / 1e6:,.0f}M "
          f"(streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
