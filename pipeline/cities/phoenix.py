"""Phoenix: every parcel's City of Phoenix property tax for 2026-27 against the City's 2026-27 general funds and its
general obligation debt service, spread as in DECISIONS.md.

Arizona taxes the limited property value (capped growth) times an assessment ratio set by the property's legal class
(10% for homes, more for commercial land); the Maricopa County Assessor's parcels give each parcel's assessed limited
value, so each parcel's City tax is that value times the City's 2026-27 rates, $1.2652 primary (the General, Parks and
Library funds) and $0.7745 secondary (general obligation debt), per $100; parcels the Assessor marks exempt pay none.
Property tax is a small part of what pays for Phoenix's services (sales tax is most of the General Fund), so this
study's comparison, each piece of land's share of the tax against its share of the costs, is about that slice.

Costs: the City Manager's 2026-27 budget, Schedule 4, general funds by department ($2,240.0M), less contingencies and
vacancy savings (reserves, not spending), and the secondary levy's debt service ($144.3M). Street Transportation's
general funds along the streets (Phoenix's streets are paid mostly from the state's highway user revenue, a separate
fund); parks and debt service over every lot; the rest over taxed lots with buildings.

Lots: the Assessor's parcels with a Phoenix property address (phoenix_fetch; owner fields not requested), inside the
City's limits. Uses and homes from the Assessor's property use descriptions; apartments by livable area, or the middle
of their unit range where none is recorded.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.phoenix
"""
from __future__ import annotations

import glob
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import RAW, WEB, classify, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "phoenix", 32612  # WGS 84 / UTM zone 12N
DIR = RAW / SLUG
RATE = (1.2652 + 0.7745) / 100
DEPTS = 2_240_012_000 - 181_921_000 + 18_385_000  # general funds less contingencies and the negative vacancy savings line
DEBT = 144_327_434
STREETS, PARKS = 3_167_000, 137_160_000
TOTAL, EVERY_LOT = DEPTS + DEBT, PARKS + DEBT
TIGER_ROADS = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_04013_roads.zip"
TIGER_PLACE = "https://www2.census.gov/geo/tiger/TIGER2025/PLACE/tl_2025_04_place.zip"
KEEP = {"S1200", "S1400", "S1730"}
LABELS = {"houses": "Houses", "condos": "Condominiums and townhouses", "plexes": "Duplexes to fourplexes", "apartments": "Apartment buildings",
          "commercial": "Commercial", "industrial": "Industrial", "exempt": "Exempt and public land", "vacant": "Vacant land",
          "farm": "Farms", "other": "Transport, utilities and other"}
CLASS = {"houses": "houses", "condos": "multi", "plexes": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial",
         "exempt": "public", "vacant": "vacant", "farm": "other", "other": "other"}


def group_of(d: str) -> str:
    d = str(d).upper()
    if re.search(r"COM AREA PARCEL|COMAREA PARCEL|COM AREA PARCELE|COMMON AREA", d):
        return "other"  # a condominium's or subdivision's common-area parcel (taxed at a nominal value; 'COM AREA NOT PA' is a unit)
    if "OPEN SPACE" in d:
        return "exempt"
    if re.search(r"EXEMPT|PROP TAX EX|WORSHIP|RELIGIOUS|SCHOOL|GOVERNMENT|MUNICIPAL|COUNTY|STATE OWNED|FEDERAL", d):
        return "exempt"
    if "VACANT" in d:
        return "vacant"
    if re.search(r"AGRICULT|FARM|CROP|ORCHARD|PASTURE|RANCH", d):
        return "farm"
    if re.search(r"RAILROAD|UTILIT|PIPELINE|ELECTRIC|AIRPORT|CANAL", d):
        return "other"
    if "APARTMENT" in d:
        return "apartments"
    if re.search(r"DUPLEX|TRIPLEX|FOURPLEX", d):
        return "plexes"
    if re.search(r"CONDO|TOWNHOUSE|\bTH\b", d):
        return "condos"
    if re.search(r"\bSFR\b|SINGLE FAM|MOBILE HOME|\bMH\b|RESIDENTIAL", d):
        return "houses"
    if re.search(r"WAREHOUS|MANUFACTUR|INDUSTRIAL|STORAGE|PROCESSING|PLANT", d):
        return "industrial"
    return "commercial"  # offices, stores, strip centres, restaurants, hotels, parking, auto repair, associated commercial parcels


def homes_of(d: str, living: float) -> float:
    d = str(d).upper()
    if "APARTMENT" in d:
        if living > 0:
            return max(5.0, round(living * 0.85 / 900))
        m = re.search(r"(\d+)\s*-\s*(\d+)\s*UNITS", d)
        return (int(m.group(1)) + int(m.group(2))) / 2 if m else 100.0
    if re.search(r"DUPLEX|TRIPLEX|FOURPLEX", d):
        per = 4 if "FOURPLEX" in d else 3 if "TRIPLEX" in d else 2
        m = re.search(r"(\d+)\s*TO\s*(\d+)", d)
        n = (int(m.group(1)) + int(m.group(2))) / 2 if m else 1
        return per * n + (1 if "ONE SFR" in d else 0)
    if group_of(d) in ("houses", "condos") and "ASSOCIATED" not in d:  # an associated parcel is a home's extra lot, not a home
        return 1.0
    return 0.0


def city_limits() -> gpd.GeoSeries:
    f = DIR / "tl_place_04.zip"
    if not f.exists():
        r = requests.get(TIGER_PLACE, timeout=600, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        f.write_bytes(r.content)
    pl = gpd.read_file(f"zip://{f}")
    return pl[pl["GEOID"].eq("0455000")].to_crs(CRS).geometry


def lots() -> gpd.GeoDataFrame:
    files = sorted(glob.glob(str(DIR / "parcels" / "part_*.parquet"))) + sorted(glob.glob(str(DIR / "parcels_extra" / "part_*.parquet")))
    p = pd.concat([gpd.read_parquet(f) for f in files], ignore_index=True)
    p = gpd.GeoDataFrame(p, geometry="geometry", crs=4326).to_crs(CRS)
    p = p[p.geometry.notna() & ~p.geometry.is_empty].drop_duplicates("APN")
    lim = city_limits().union_all()
    p = p[p.geometry.representative_point().within(lim)].copy()  # county islands with Phoenix addresses are outside the City
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0.0)  # noqa: E731
    exempt = p["ExemptStatus"].fillna("").str.strip().str.lower().eq("active")
    # the Assessor's flag misses most exemptions that the use description states: tax-exempt organisations ('PROP TAX EX, ...'),
    # worship, public schools and County, municipal (leased: excise tax instead), State and federal property
    ud = p["PropertyUseDescription"].fillna("").astype(str).str.upper()
    exempt |= ud.str.contains(r"^PROP TAX EX|EXEMPT|WORSHIP|RELIGIOUS|COUNTY |MUNICIPAL|STATE OWNED|FEDERAL|SCHOOL DIST", regex=True)
    p["tax"] = np.where(exempt, 0.0, num("AssessedLimitedPropertyValue") * RATE)
    p["value"], p["land"] = num("FullCashValue"), num("LandFullCashValue")
    p["built"] = num("ImprovementFullCashValue") > 0
    d = p["PropertyUseDescription"].fillna("").astype(str)
    p["desc"] = d
    p["group"] = d.map(group_of)
    living = num("LivableArea_SqFt")
    p["homes"] = [homes_of(x, l) for x, l in zip(d, living)]
    p["floor"] = living * 0.092903
    p.loc[(p["tax"] <= 0) & ~p["group"].isin(["other", "farm"]), "group"] = "exempt"
    p.loc[p["group"].isin(["commercial", "industrial"]) & ~p["built"], "group"] = "vacant"
    p["geometry"] = p.geometry.make_valid().buffer(0)
    return p[p.geometry.area > 0].reset_index(drop=True)[["APN", "tax", "value", "land", "built", "desc", "group", "homes", "floor", "geometry"]]


def streets() -> gpd.GeoSeries:
    f = DIR / "tl_roads_04013.zip"
    if not f.exists():
        r = requests.get(TIGER_ROADS, timeout=600, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        f.write_bytes(r.content)
    r = gpd.read_file(f"zip://{f}")
    return r[r["MTFCC"].isin(KEEP)].to_crs(CRS).geometry


def build() -> None:
    p = lots()
    ctr = p.geometry.centroid  # condominium units drawn as copies of their building count once: centres within 2 m, areas within 1%
    p["key"] = ((ctr.x / 2).round().astype("int64").astype(str) + "_" + (ctr.y / 2).round().astype("int64").astype(str) + "_"
                + (np.log(p.geometry.area.clip(lower=1)) * 100).round().astype("int64").astype(str))
    rank = {"exempt": 0, "other": 1, "farm": 2, "vacant": 3, "industrial": 4, "commercial": 5, "houses": 6, "plexes": 7, "condos": 8, "apartments": 9}
    a = p.sort_values("value", ascending=False).groupby("key").agg(
        tax=("tax", "sum"), value=("value", "sum"), land=("land", "sum"), built=("built", "any"), homes=("homes", "sum"), floor=("floor", "sum"),
        desc=("desc", "first"), group=("group", lambda s: max(s, key=lambda x: rank.get(x, 1)) if (s != "exempt").any() else "exempt"))
    stacked = len(p) - len(a)
    p = gpd.GeoDataFrame(a.reset_index(), geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(a.index).values, crs=CRS)
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & ~p["group"].isin(["vacant", "farm"])
    spend = {"streets": float(STREETS), "every_lot": float(EVERY_LOT), "taxed_lot": float(TOTAL - STREETS - EVERY_LOT)}
    rd = streets()
    x0, y0, x1, y1 = p.total_bounds
    rd = gpd.clip(gpd.GeoSeries(rd, crs=CRS).cx[x0 - 100:x1 + 100, y0 - 100:y1 + 100], p.geometry.buffer(60).union_all().simplify(20))
    cost, info = spread(p, rd, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups from the use descriptions; transport and utilities to other
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Phoenix", "country": "United States", "centre": [33.45, -112.07], "year": 2026, "currency": "USD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Phoenix: tax ${summary['tax_total'] / 1e6:,.0f}M on {len(p):,} lots ({stacked:,} stacked outlines merged); budget ${info['total'] / 1e6:,.0f}M; "
          f"cost to tax {k:.3f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero; homes {p['homes'].sum():,.0f}")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
