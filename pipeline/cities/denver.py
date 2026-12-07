"""Denver: every parcel's 2025 City and County of Denver property tax (payable in 2026): its local taxable assessed
value (Colorado now assesses separately for local governments and for schools) times the City and County's
direct rate, 26.328 mills for 2025 (Denver's financial statements, as reported), on the City's parcels (condominium
units drawn as copies of their building's lot are grouped by outline), against the City's 2026 budget, spread as in
DECISIONS.md.

    ~/Documents/GitHub/road-danger/.venv/bin/python -c "from pipeline.cities.denver import fetch; fetch()"   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.denver
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import requests

from ..common import classify, RAW

SLUG, CRS = "denver", 32613  # WGS 84 / UTM zone 13N
DIR = RAW / SLUG
LAYER = "https://services1.arcgis.com/zdB7qR0BtYrg0Xpl/arcgis/rest/services/ODC_PROP_PARCELS_A/FeatureServer/245/query"
FIELDS = ("SCHEDNUM,PROP_CLASS,D_CLASS,D_CLASS_CN,ZONE_10,APPRAISED_LAND_VALUE,APPRAISED_IMP_VALUE,APPRAISED_TOTAL_VALUE,"
          "TAXABLE_AMT_LOCAL,EXEMPT_AMT_LOCAL,LAND_AREA,TOT_UNITS,RES_ORIG_YEAR_BUILT,COM_ORIG_YEAR_BUILT")
MILLS = 26.328  # City and County of Denver direct rate, tax year 2025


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
                                                              "orderByFields": "OBJECTID", "resultOffset": off, "resultRecordCount": 2000})
                r.raise_for_status()
                got = r.json().get("features")
                if got is None:
                    raise ValueError("no features")
                return got
            except Exception:
                time.sleep(4 * (attempt + 1))
        raise SystemExit(f"failed at offset {off}")

    with ThreadPoolExecutor(5) as ex:
        feats = [x for got in ex.map(get, range(0, total, 2000)) for x in got]
    g = gpd.GeoDataFrame.from_features(feats, crs=4326)
    g.to_parquet(f)
    print(f"Denver: {len(g):,} parcels fetched")
    return g


# --- build -------------------------------------------------------------------------------------------------------------
import json  # noqa: E402

import pandas as pd  # noqa: E402

from ..common import WEB, grid, groups_table, spread, write_grid, write_json  # noqa: E402

COMMERCIAL_RATE = 0.27  # Colorado's non-residential assessment rate for 2025, for commercial condominiums (only appraised values open)
# 2026 General Fund, from the 2027 Proposed Budget book's Schedule 100B (2026 appropriated; the book's pages are text
# to PyMuPDF though not to pypdf): total expenditures $1,663.1 million (appropriations $1,676.3 million less the
# estimated unspent); Transportation and Infrastructure ($114.2 million: streets, snow and solid waste) along the streets;
# Parks and Recreation (administration $5.3 million, parks and planning $47.5 million, recreation $32.6 million: $85.4
# million; the library and arts and venues are in the same group but are services, not land) over all lots; the rest
# over taxed lots with buildings. Denver International Airport, Wastewater and the other enterprises are outside the fund.
TOTAL, STREETS_COST, EVERY_LOT = 1_663.08, 114.24, 85.45
CLASS = {"houses": "houses", "apartments": "multi", "condos": "multi", "commercial": "commercial", "industrial": "industrial",
         "vacant": "vacant", "exempt": "public", "other": "other"}
LABELS = {"houses": "Houses, rowhouses, duplexes and triplexes", "apartments": "Apartment buildings (four or more units)", "condos": "Condominiums",
          "commercial": "Commercial, offices and hotels", "industrial": "Industrial and warehouses", "vacant": "Vacant land",
          "exempt": "Exempt (public, institutional, nonprofit)", "other": "Other"}


def group(cn: str) -> str:
    c = str(cn or "").upper()
    if "CONDOMINIUM" in c and c.startswith("RESIDENTIAL"):
        return "condos"
    if c.startswith("SFR") or any(w in c for w in ("ROWHOUSE", "DUPLEX", "TRIPLEX", "MH /")):
        return "houses"
    if any(w in c for w in ("APARTMENT", "4 TO 8 UNITS", "MULTI UNIT")):
        return "apartments"
    if "CHURCH" in c or "SCHOOL" in c or "PARK" in c:
        return "other"
    if c.startswith("INDUSTRIAL"):
        return "industrial"
    if c.startswith(("COMMERCIAL", "RETAIL", "OFFICE")) or "HOTEL" in c:
        return "commercial"
    if "VACANT" in c or "LAND" in c:
        return "vacant"
    return "other"


def lots() -> tuple[gpd.GeoDataFrame, dict]:
    p = fetch().to_crs(CRS)
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    p["taxable"], p["value"], p["land"] = num("TAXABLE_AMT_LOCAL"), num("APPRAISED_TOTAL_VALUE"), num("APPRAISED_LAND_VALUE")
    p["built"] = num("APPRAISED_IMP_VALUE") > 0
    # condominium units' values are in the Assessor's characteristics tables, not on their parcels
    res = pd.read_csv(DIR / "condo_units_res.csv", dtype={"PARID": str})
    com = pd.read_csv(DIR / "condo_units_com.csv", dtype={"PARID": str})
    unit_tax = pd.concat([res.set_index("PARID")["ASMT_TAXABLE"], com.set_index("PARID")["APPR_TOT_LOC"] * COMMERCIAL_RATE])
    unit_val = pd.concat([res.set_index("PARID")["TOTAL_VALUE"], com.set_index("PARID")["TOTAL_VALUE"]])
    sched = p["SCHEDNUM"].astype(str)
    hit = sched.isin(unit_tax.index)
    p.loc[hit, "taxable"] = sched[hit].map(unit_tax).fillna(0).values
    p.loc[hit, "value"] = sched[hit].map(unit_val).fillna(0).values
    p.loc[hit, "built"] = True
    p["group"] = p["D_CLASS_CN"].map(group)
    p["desc"] = p["D_CLASS_CN"].fillna("").astype(str)
    # dwelling units on residential parcels (TOT_UNITS also counts hotel rooms and the like); no floor area in the file
    p["homes"] = num("TOT_UNITS").where(p["group"].isin(["houses", "apartments", "condos"]), 0.0)
    # condominium units are drawn as copies of their building's lot, stacked: one lot per outline, the units summed
    p["key"] = p.geometry.normalize().to_wkb(hex=True)
    agg = p.groupby("key").agg(desc=("desc", "first"), taxable=("taxable", "sum"), value=("value", "sum"), land=("land", "max"), built=("built", "any"), homes=("homes", "sum"),
                               group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    p = gpd.GeoDataFrame(agg, geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS).reset_index(drop=True)
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    p["tax"] = p["taxable"] * MILLS / 1000
    p.loc[p["tax"] <= 0, "group"] = "exempt"
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & (p["group"] != "vacant")
    return p, {"parcels": int(hit.size), "condo_units_valued": int(hit.sum()), "lots": int(len(p)), "taxable_local": float(p["taxable"].sum())}


def streets(bounds) -> gpd.GeoSeries:
    f = DIR / "osm_roads.geojson"
    if not f.exists():
        w, s_, e, n = bounds
        q = ('[out:json][timeout:300];area["name"="Denver"]["boundary"="administrative"]->.a;'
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
    spend = {"streets": STREETS_COST * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TOTAL - STREETS_COST - EVERY_LOT) * 1e6}
    cost, info = spread(p, streets(gpd.GeoSeries(p.geometry, crs=CRS).to_crs(4326).total_bounds), spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Denver", "country": "United States", "centre": [39.7392, -104.9903], "year": 2026, "currency": "USD"}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "left_out_note": "the airport, wastewater and the other enterprises are outside the General Fund", "roll": roll,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Denver: {roll['parcels']:,} parcels ({roll['condo_units_valued']:,} condominium units valued from the Assessor's tables) in "
          f"{len(p):,} lots; City tax ${p['tax'].sum() / 1e6:,.0f}M at {MILLS} mills; budget spread ${info['total'] / 1e6:,.0f}M "
          f"(streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
