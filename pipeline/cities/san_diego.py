"""San Diego: every parcel's share of the City of San Diego's property tax for FY2027 against the City's FY2027 General
Fund, spread as in DECISIONS.md.

California's property tax is the 1% general levy on Proposition 13 assessed values, shared among the agencies of each
tax rate area, so the City's property tax is its share, as in Los Angeles: the FY2027 adopted General Fund property tax
($881.0M: the City's share of the 1% levy and the property tax it receives in place of vehicle licence fees) is spread
over the City's parcels by their net assessed value (the County's parcel service: assessed land and improvements, less
the $7,000 homeowners' exemption where owner-occupied; parcels the Assessor marks non-taxable pay none).

Costs: the FY2027 Adopted Budget, General Fund expenditures by department (Schedule I, $2,256,647,832; the City levies
no separate debt rate). Transportation and Stormwater along the streets (the City pays for its storm drains from the
General Fund, and they run under its streets); Parks & Recreation over every lot; the rest over taxed lots with
buildings. Water, wastewater and the airports are their own funds.

Lots: SanGIS parcels (SITUS_JURIS SD; owner fields not requested). Condominium units are parcels of their own, each
drawn as its building: one lot per outline, its units summed (as in Los Angeles). Uses: the Assessor's Nucleus use codes
(pipeline/sd_use_codes.py). Homes: the Assessor's dwelling units (UNITQTY), at least one on a house. Floor space: living
area for homes, usable area otherwise; by use from the use codes.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.san_diego
"""
from __future__ import annotations

import glob

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import RAW, WEB, classify, grid, groups_table, spread, write_grid, write_json
from ..sd_use_codes import USE

SLUG, CRS = "san-diego", 32611  # WGS 84 / UTM zone 11N
DIR = RAW / SLUG
CITY_TAX = 881_000_000
GF = 2_256_647_832
STREETS = 133_801_303 + 68_254_803  # Transportation; Stormwater
PARKS = 195_764_914
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_06073_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
LABELS = {"houses": "Houses", "condos": "Condominiums and co-operatives", "plexes": "Duplexes to fourplexes", "apartments": "Apartment buildings",
          "commercial": "Commercial", "industrial": "Industrial", "exempt": "Exempt and public land", "vacant": "Vacant land",
          "farm": "Farms and rural land", "other": "Transport, utilities and other"}
CLASS = {"houses": "houses", "condos": "multi", "plexes": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial",
         "exempt": "public", "vacant": "vacant", "farm": "other", "other": "other"}
FLOOR_KEYS = ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth")


def group_of(code: str) -> str:
    c = int(code) if str(code).strip().isdigit() else -1
    if 90 <= c <= 99 or 110 <= c <= 117 or c in (881, 887):
        return "houses"
    if c in (120, 130):
        return "plexes"
    if 140 <= c <= 163 or 320 <= c <= 322:
        return "apartments"
    if 170 <= c <= 182:
        return "condos"
    if c in (100, 200, 400, 700, 800) or 190 <= c <= 193:
        return "vacant"
    if 500 <= c <= 650 or 870 <= c <= 885:
        return "farm"
    if 200 < c < 400 or 700 < c < 850 or c in (888, 890):
        return "commercial"
    if 400 < c < 500:
        return "industrial"
    if 850 <= c <= 866:
        return "exempt"
    return "other"  # 060-070 information parcels and time shares, 867 state assessed (utilities, rail), 900-910 taxable government land


def floor_cat(code: str) -> str:
    c = int(code) if str(code).strip().isdigit() else -1
    if 90 <= c <= 199 or c in (217, 881, 887):
        return "f_res"
    if c in (211, 220, 221, 280, 281, 300, 391, 392, 390):
        return "f_off"
    if c in (260, 261, 262, 263, 264, 265, 266, 267, 70):
        return "f_hot"
    if c in (310, 311, 312):
        return "f_par"
    if 400 <= c < 500:
        return "f_ind"
    if 200 < c < 400:
        return "f_ret"
    return "f_oth"


def lots() -> gpd.GeoDataFrame:
    p = pd.concat([gpd.read_parquet(f) for f in sorted(glob.glob(str(DIR / "parcels" / "part_*.parquet")))], ignore_index=True)
    p = gpd.GeoDataFrame(p, geometry="geometry", crs=4326).to_crs(CRS)
    p = p[p.geometry.notna() & ~p.geometry.is_empty].drop_duplicates("APN")
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0.0)  # noqa: E731
    p["land"], p["value"] = num("ASR_LAND"), num("ASR_TOTAL")
    taxable = p["TAXSTAT"].fillna("").str.strip().str.upper().ne("N")
    hox = np.where(p["OWNEROCC"].fillna("").str.strip().str.upper().isin(["Y", "T", "1"]), 7_000.0, 0.0)
    p["net"] = np.where(taxable, (p["value"] - hox).clip(lower=0), 0.0)
    code = p["NUCLEUS_USE_CD"].fillna("").astype(str).str.strip().str.zfill(3)
    p["group"] = code.map(group_of)
    p["desc"] = code.map(USE).fillna("")
    units = num("UNITQTY")
    p["homes"] = np.select([p["group"].eq("houses"), p["group"].isin(["condos", "plexes", "apartments"]), code.eq("217")],
                           [units.clip(lower=1), units.clip(lower=1), units], 0.0)
    living, usable = num("TOTAL_LVG_AREA"), num("USABLE_SQ_FEET")
    fl = np.where(p["group"].isin(["houses", "condos", "plexes", "apartments"]), living.where(living > 0, usable), usable.where(usable > 0, living))
    cat = code.map(floor_cat)
    for k in FLOOR_KEYS:
        p[k] = np.where(cat == k, fl, 0.0)
    mixed = code.eq("217")  # a combination commercial and residential building: its floor shared evenly (the roll gives no split)
    p["f_res"] = np.where(mixed, fl / 2, p["f_res"])
    p["f_ret"] = np.where(mixed, fl / 2, p["f_ret"])
    p["floor"] = fl * 0.092903
    p["built"] = num("ASR_IMPR") > 0
    # condominium units are drawn as copies of their building's lot: one lot per outline, the units summed
    p["key"] = p.geometry.normalize().to_wkb(hex=True)
    rank = {"exempt": 0, "other": 1, "farm": 2, "vacant": 3, "industrial": 4, "commercial": 5, "houses": 6, "plexes": 7, "condos": 8, "apartments": 9}
    agg = p.sort_values("value", ascending=False).groupby("key").agg(
        desc=("desc", "first"), value=("value", "sum"), net=("net", "sum"), land=("land", "sum"), built=("built", "any"), homes=("homes", "sum"),
        floor=("floor", "sum"), group=("group", lambda s: max(s, key=lambda x: rank.get(x, 1)) if (s != "exempt").any() else "exempt"),
        **{k: (k, "sum") for k in FLOOR_KEYS})
    p = gpd.GeoDataFrame(agg, geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS).reset_index(drop=True)
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    p["tax"] = p["net"] * CITY_TAX / p["net"].sum()
    p.loc[(p["tax"] <= 0) & ~p["group"].isin(["other", "farm"]), "group"] = "exempt"
    p.loc[p["group"].isin(["commercial", "industrial"]) & ~p["built"], "group"] = "vacant"
    return p


def streets() -> gpd.GeoSeries:
    f = DIR / "tl_roads_06073.zip"
    if not f.exists():
        r = requests.get(TIGER, timeout=600, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        f.write_bytes(r.content)
    r = gpd.read_file(f"zip://{f}")
    return r[r["MTFCC"].isin(KEEP)].to_crs(CRS).geometry


def build() -> None:
    p = lots()
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & ~p["group"].isin(["vacant", "farm"])
    spend = {"streets": float(STREETS), "every_lot": float(PARKS), "taxed_lot": float(GF - STREETS - PARKS)}
    rd = streets()
    x0, y0, x1, y1 = p.total_bounds
    rd = gpd.clip(gpd.GeoSeries(rd, crs=CRS).cx[x0 - 100:x1 + 100, y0 - 100:y1 + 100], p.geometry.buffer(60).union_all().simplify(20))
    cost, info = spread(p, rd, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net_balance"] = p["tax"] - p["cost"]
    p = p.rename(columns={"net": "net_value"}).rename(columns={"net_balance": "net"})
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "San Diego", "country": "United States", "centre": [32.72, -117.16], "year": 2026, "currency": "USD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"San Diego: tax ${summary['tax_total'] / 1e6:,.0f}M on {len(p):,} lots; budget ${info['total'] / 1e6:,.0f}M; cost to tax {k:.3f}; "
          f"{len(g):,} squares, {summary['cells_surplus']:,} above zero; homes {p['homes'].sum():,.0f}")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
