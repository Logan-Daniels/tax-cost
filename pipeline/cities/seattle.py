"""Seattle: every parcel's share of the City's 2026 property tax levies, from King County's parcels with their 2026
taxable land and improvement values (Washington taxes every kind of property at the same rate, and the City's rate
is the same everywhere in it, so its tax follows the taxable value), against the City's 2026 adopted operating
budget, spread as in DECISIONS.md.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.seattle
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import pandas as pd
import requests

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "seattle", 32610  # WGS 84 / UTM zone 10N
DIR = RAW / SLUG
LAYER = "https://services.arcgis.com/Ej0PsM5Aw677QF1W/arcgis/rest/services/PARCEL_ADDRESS_PUB_AREA_3069/FeatureServer/0/query"
FIELDS = "PIN,MAJOR,MINOR,PROPTYPE,PREUSE_CODE,PREUSE_DESC,KCA_ZONING,LOTSQFT,APPRLNDVAL,APPR_IMPR,TAX_LNDVAL,TAX_IMPR"
# the City's 2026 property tax: the General Fund levy, $323.2 million (2026 budget's revenue forecast), and the
# voter-approved levies: transportation $190.6 million (SDOT's 2026 delivery plan), families, education, preschool and
# promise about $204.5 million (the first year of at most $1,258.3 million over 2026-2031, rising 1% a year), housing
# about $138.6 million ($970 million over seven years), library about $31.3 million ($219.1 million over seven) and
# election vouchers about $4.5 million; the voted bond levies are left out. About $892.7 million, partly estimated
# (it moves the dollar figures, not the ratios)
CITY_TAX = 892.7e6
# 2026 adopted operating budget (data.seattle.gov 8u2j-imqx), $7,308 million, less City Light and Seattle Public
# Utilities (paid by rates) and the internal service departments (Human Resources, Finance and Administrative
# Services, IT), whose costs are already in the other departments' budgets: SDOT along the streets; Parks and
# Recreation over all lots; the rest over taxed lots with buildings
TOTAL, LEFT_OUT = 7_308.0, 1_295.0 + 1_205.0 + 486.0 + 399.0 + 286.0
STREETS_COST, EVERY_LOT = 326.0, 273.0
CLASS = {"houses": "houses", "apartments": "multi", "condos": "multi", "commercial": "commercial", "industrial": "industrial",
         "vacant": "vacant", "exempt": "public", "other": "other"}
LABELS = {"houses": "Houses (one to four units)", "apartments": "Apartment buildings (five or more units)", "condos": "Condominiums",
          "commercial": "Commercial and offices", "industrial": "Industrial", "vacant": "Vacant land",
          "exempt": "Exempt (public, institutional, nonprofit)", "other": "Other"}


def group(proptype: str, use: str) -> str:
    u, t = str(use or "").lower(), str(proptype or "").upper()
    if t == "K" or "condo" in u:
        return "condos"
    if "single family" in u or "duplex" in u or "triplex" in u or "4-plex" in u or "townhouse" in u or "mobile home" in u:
        return "houses"
    if "apartment" in u or "residential" in u:
        return "apartments"
    if "vacant" in u:
        return "vacant"
    if any(w in u for w in ("industrial", "warehouse", "manufactur", "terminal", "shipyard", "utility")):
        return "industrial"
    if t == "C" or any(w in u for w in ("office", "retail", "restaurant", "hotel", "shopping", "parking", "service", "commercial", "bank")):
        return "commercial"
    return "other"


def fetch() -> gpd.GeoDataFrame:
    f = DIR / "parcels.parquet"
    if f.exists():
        return gpd.read_parquet(f)
    DIR.mkdir(parents=True, exist_ok=True)
    total = requests.get(LAYER, timeout=120, params={"where": "CTYNAME='SEATTLE'", "returnCountOnly": "true", "f": "json"}).json()["count"]

    def get(off):
        for attempt in range(8):
            try:
                r = requests.get(LAYER, timeout=240, params={"where": "CTYNAME='SEATTLE'", "outFields": FIELDS, "outSR": 4326, "f": "geojson",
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


def density(p: pd.DataFrame, first: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Dwelling units and floor area (m²) per parcel from the Assessor's extracts (data/raw/seattle/kc_extracts): houses'
    living units and living area (EXTR_ResBldg), apartment complexes' units (EXTR_AptComplex), commercial buildings'
    gross area, apartment buildings included (EXTR_CommBldg), and a condominium's units and their average size
    (EXTR_CondoComplex) on the first parcel of its building, where its accounts go too."""
    x = DIR / "kc_extracts"
    rd = lambda n, cols: pd.read_csv(x / n, dtype=str, encoding="latin-1", usecols=cols)  # noqa: E731
    pin = lambda d: d["Major"].str.strip().str.zfill(6) + d["Minor"].str.strip().str.zfill(4)  # noqa: E731
    n = lambda d, c: pd.to_numeric(d[c], errors="coerce").fillna(0)  # noqa: E731
    res, apt = rd("EXTR_ResBldg.csv", ["Major", "Minor", "NbrLivingUnits", "SqFtTotLiving"]), rd("EXTR_AptComplex.csv", ["Major", "Minor", "NbrUnits"])
    com, con = rd("EXTR_CommBldg.csv", ["Major", "Minor", "BldgGrossSqFt"]), rd("EXTR_CondoComplex.csv", ["Major", "NbrUnits", "AvgUnitSize"])
    units = pd.concat([n(res, "NbrLivingUnits").groupby(pin(res)).sum(), n(apt, "NbrUnits").groupby(pin(apt)).sum()]).groupby(level=0).sum()
    sqft = pd.concat([n(res, "SqFtTotLiving").groupby(pin(res)).sum(), n(com, "BldgGrossSqFt").groupby(pin(com)).sum()]).groupby(level=0).sum()
    cmaj = con["Major"].str.strip().str.zfill(6)
    c_units, c_sqft = n(con, "NbrUnits").groupby(cmaj).sum(), (n(con, "NbrUnits") * n(con, "AvgUnitSize")).groupby(cmaj).sum()
    key = p["MAJOR"].astype(str).str.zfill(6) + p["MINOR"].astype(str).str.zfill(4)
    major = p["MAJOR"].astype(str).str.zfill(6)
    homes = key.map(units).fillna(0) + major.map(c_units).fillna(0).where(first, 0.0)
    floor = (key.map(sqft).fillna(0) + major.map(c_sqft).fillna(0).where(first, 0.0)) * 0.092903
    return homes, floor


def floor_uses(p: pd.DataFrame, first: pd.Series) -> pd.DataFrame:
    """Each parcel's floor space by use (common.FLOOR_USES, m²): houses' living area; commercial buildings section by section
    (EXTR_CommBldgSection: an apartment building's shops and garage are sections of their own), by the Assessor's section
    use (lookup type 118); a condominium's units by unit type (lookup type 150: flats, townhouses, retail, office, parking),
    on the first parcel of its building, where its units' homes go."""
    import re
    x = DIR / "kc_extracts"
    lu = pd.read_csv(x / "EXTR_LookUp.csv", dtype=str, encoding="latin-1").apply(lambda c: c.str.strip())
    look = lambda typ: dict(zip(lu.loc[lu["LUType"].eq(typ), "LUItem"], lu.loc[lu["LUType"].eq(typ), "LUDescription"].str.upper()))  # noqa: E731

    def cat(d: str) -> str:
        if re.search(r"HOTEL|MOTEL", d):
            return "f_hot"
        if re.search(r"PARKING|GARAGE, STORAGE", d):
            return "f_par"
        if "OFFICE" in d:
            return "f_off"
        if re.search(r"RETAIL|STORE|RESTAURANT|SUPERMARKET|SHOP|BANK|MARKET|MALL|SERVICE|TAVERN|\bBAR\b", d):
            return "f_ret"
        if re.search(r"WAREHOUSE|INDUSTRIAL|MANUFACTUR|STORAGE|LABORATOR|FLEX", d):
            return "f_ind"
        if re.search(r"APARTMENT|MULTIPLE RES|FLAT|TOWNHOUSE|SFR|LIVE", d) and not re.search(r"ASSISTED|ELDERLY|NURSING", d):
            return "f_res"
        return "f_oth"

    rd = lambda n, cols: pd.read_csv(x / n, dtype=str, encoding="latin-1", usecols=cols)  # noqa: E731
    pin = lambda d: d["Major"].str.strip().str.zfill(6) + d["Minor"].str.strip().str.zfill(4)  # noqa: E731
    num = lambda d, c: pd.to_numeric(d[c], errors="coerce").fillna(0)  # noqa: E731
    sec = rd("EXTR_CommBldgSection.csv", ["Major", "Minor", "SectionUse", "GrossSqFt"])
    sec_cat = sec["SectionUse"].str.strip().map(look("118")).fillna("").map(cat)
    by_pin = pd.DataFrame({"pin": pin(sec), "cat": sec_cat, "a": num(sec, "GrossSqFt")}).pivot_table(index="pin", columns="cat", values="a", aggfunc="sum", fill_value=0)
    res = rd("EXTR_ResBldg.csv", ["Major", "Minor", "SqFtTotLiving"])
    res_area = num(res, "SqFtTotLiving").groupby(pin(res)).sum()
    cu = rd("EXTR_CondoUnit2.csv", ["Major", "UnitType", "Footage"])
    cu_cat = cu["UnitType"].str.strip().map(look("150")).fillna("").map(cat)
    by_major = pd.DataFrame({"major": cu["Major"].str.strip().str.zfill(6), "cat": cu_cat, "a": num(cu, "Footage")}).pivot_table(index="major", columns="cat", values="a", aggfunc="sum", fill_value=0)
    key = p["MAJOR"].astype(str).str.zfill(6) + p["MINOR"].astype(str).str.zfill(4)
    major = p["MAJOR"].astype(str).str.zfill(6)
    out = pd.DataFrame(index=p.index)
    for k in ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"):
        v = key.map(by_pin[k]).fillna(0) if k in by_pin else pd.Series(0.0, index=p.index)
        v = v + (major.map(by_major[k]).fillna(0).where(first, 0.0) if k in by_major else 0.0)
        if k == "f_res":
            v = v + key.map(res_area).fillna(0)
        out[k] = v * 0.092903
    return out


def lots() -> tuple[gpd.GeoDataFrame, dict]:
    p = fetch().to_crs(CRS)
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    p["taxable"] = num("TAX_LNDVAL") + num("TAX_IMPR")
    p["value"] = num("APPRLNDVAL") + num("APPR_IMPR")
    p["land"] = num("APPRLNDVAL")
    p["built"] = num("APPR_IMPR") > 0
    # condominium buildings: the parcel layer carries little of their units' value, which the Assessor keeps as separate
    # accounts under the building's major number (EXTR_RPAcct); every account under a condominium's major goes to it
    acct = pd.read_csv(DIR / "rpacct" / "EXTR_RPAcct_NoName.csv", dtype=str, encoding="latin-1", usecols=["Major", "Minor", "BillYr", "ApprLandVal", "ApprImpsVal",
                                                                                         "TaxableLandVal", "TaxableImpsVal"])
    for c in ("ApprLandVal", "ApprImpsVal", "TaxableLandVal", "TaxableImpsVal"):
        acct[c] = pd.to_numeric(acct[c], errors="coerce").fillna(0)
    by_major = acct.groupby("Major").agg(taxable=("TaxableLandVal", "sum"), imps=("TaxableImpsVal", "sum"), land=("ApprLandVal", "sum"),
                                         appr=("ApprImpsVal", "sum"))
    condo = p["PROPTYPE"].astype(str).str.upper().eq("K")
    major = p["MAJOR"].astype(str).str.zfill(6)
    first = condo & ~major.duplicated()  # a building on several parcels takes its units' values once, on the first
    m = by_major.reindex(major[first])
    p.loc[first, "taxable"] = (m["taxable"] + m["imps"]).fillna(0).values
    p.loc[first, "value"] = (m["land"] + m["appr"]).fillna(0).values
    p.loc[first, "land"] = m["land"].fillna(0).values
    p.loc[first, "built"] = True
    p.loc[condo & ~first, ["taxable", "value", "land"]] = 0.0
    p["homes"], p["floor"] = density(p, first)
    p = p.join(floor_uses(p, first))
    p["group"] = [group(t, u) for t, u in zip(p["PROPTYPE"], p["PREUSE_DESC"])]
    p["desc"] = p["PREUSE_DESC"].fillna("").astype(str)
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    p["tax"] = p["taxable"] * CITY_TAX / p["taxable"].sum()
    p.loc[p["tax"] <= 0, "group"] = "exempt"
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & (p["group"] != "vacant")
    return p, {"parcels": int(len(p)), "taxable_value": float(p["taxable"].sum())}


def streets(bounds) -> gpd.GeoSeries:
    """OpenStreetMap's streets in Seattle (the City's own boundary, inside a box around its parcels); freeways out."""
    import json

    f = DIR / "osm_roads.geojson"
    if not f.exists():
        w, s_, e, n = bounds
        q = ('[out:json][timeout:300];area["name"="Seattle"]["boundary"="administrative"]["admin_level"="8"]->.a;'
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
    meta = {"slug": SLUG, "name": "Seattle", "country": "United States", "centre": [47.6062, -122.3321], "year": 2026, "currency": "USD"}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": LEFT_OUT * 1e6,
               "left_out_note": "City Light, Seattle Public Utilities and the internal service departments", "roll": roll,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Seattle: {len(p):,} parcels, City tax ${p['tax'].sum() / 1e6:,.0f}M; budget spread ${info['total'] / 1e6:,.0f}M "
          f"(streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
