"""Raleigh: every parcel's share of the City's FY2027 property tax, against its FY2027 General Fund and General Debt
Service Fund, spread as in DECISIONS.md.

North Carolina taxes every kind of property at one rate (Raleigh's is 37.2 cents per $100 of assessed value for
FY2027, up 1.7 cents), so each parcel's tax is its share of the City's taxable value, scaled to the FY2027 adopted
budget's property tax across all funds ($443.7 million: the General Fund's $333.3 million, the General Debt Service
Fund's $64.3 million, and the rest in the housing, parks and other dedicated funds). Parcels the county marks exempt
pay none.

Costs: the FY2027 adopted General Fund ($652.8 million) and General Debt Service Fund ($122.1 million): Transportation
Services along the streets; Parks, Recreation and Cultural Resources and debt service over all lots; the rest (police,
fire, engineering, planning, the special appropriations and administration) over taxed lots with buildings. Water,
stormwater and solid waste are self-funded enterprises, outside the General Fund.

Lots: Wake County's parcels (fetch_parcels.py in data/raw/raleigh) whose city is Raleigh; condominium units, stacked on
their building, are summed onto it. Homes are the county's dwelling units on residential and apartment parcels (and
the Housing Authority's exempt public housing); units on commercial parcels are suites and hotel rooms.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.raleigh
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "raleigh", 32617  # WGS 84 / UTM zone 17N
DIR = RAW / SLUG
CITY_TAX = 443_741_829  # FY2027 adopted, property tax in all funds
TOTAL = 652.771459 + 122.147764  # General Fund and General Debt Service Fund
STREETS = 47.990820  # Transportation Services
EVERY_LOT = 83.828301 + 122.147764  # Parks, Recreation and Cultural Resources; debt service
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_37183_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
GROUPS = {"Residential Less Than 10 Acres": "houses", "Residential 10 Acres or More": "houses", "Apartment": "apartments", "Retirement Home": "apartments",
          "Commercial": "commercial", "Industrial": "industrial", "Vacant": "vacant", "Agriculture": "farm", "Horticulture": "farm", "Forestry": "farm",
          "EXEMPT": "exempt", "Part Exempt": "commercial", "HOA": "other", "Condo Complex": "other", "State Assessed": "other",
          "Acre With Improvement, No House": "other"}
LABELS = {"houses": "Houses", "condos": "Condominiums and townhouses on shared outlines", "apartments": "Apartment buildings", "commercial": "Commercial",
          "industrial": "Industrial", "exempt": "Exempt and public land", "vacant": "Vacant land", "farm": "Farms", "other": "Common areas and other"}
CLASS = {"houses": "houses", "condos": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial", "exempt": "public",
         "vacant": "vacant", "farm": "other", "other": "other"}


def lots() -> gpd.GeoDataFrame:
    p = gpd.read_parquet(DIR / "wake_parcels.parquet")
    p = p[p["CITY_DECODE"].astype(str).str.upper().eq("RALEIGH")].to_crs(CRS)
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    p["value"], p["land"] = num("TOTAL_VALUE_ASSD"), num("LAND_VAL")
    p["built"] = num("BLDG_VAL") > 0
    cls = p["LAND_CLASS_DECODE"].astype(str).str.strip()
    p["group"] = cls.map(GROUPS).fillna("other")
    p["desc"] = p["TYPE_USE_DECODE"].fillna("").astype(str) + " | " + p["EXEMPTDESC"].fillna("").astype(str)
    units = num("TOTUNITS")
    housing = cls.isin(["Residential Less Than 10 Acres", "Residential 10 Acres or More", "Apartment", "Retirement Home", "Part Exempt"])
    public_housing = cls.eq("EXEMPT") & p["EXEMPTSTAT"].astype(str).str.strip().eq("PHA")
    p["homes"] = units.where(housing | public_housing, 0.0)
    p["taxable"] = p["value"].where(cls.ne("EXEMPT"), 0.0)
    p["key"] = p.geometry.normalize().to_wkb(hex=True)  # condominium units stacked on their building's outline
    n = p.groupby("key")["REID"].transform("size")
    p.loc[(n > 1) & p["group"].eq("houses"), "group"] = "condos"
    agg = p.groupby("key").agg(desc=("desc", "first"), value=("value", "sum"), land=("land", "max"), taxable=("taxable", "sum"), built=("built", "any"), homes=("homes", "sum"),
                               group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    out = gpd.GeoDataFrame(agg.reset_index(drop=True), geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    out = out[out.geometry.area > 0].reset_index(drop=True)
    out["tax"] = out["taxable"] * CITY_TAX / out["taxable"].sum()
    out.loc[(out["tax"] <= 0) & ~out["group"].isin(["other"]), "group"] = "exempt"
    return out


def streets() -> gpd.GeoSeries:
    f = DIR / "tl_roads_37183.zip"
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
    spend = {"streets": STREETS * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TOTAL - STREETS - EVERY_LOT) * 1e6}
    rd = streets()
    x0, y0, x1, y1 = p.total_bounds
    rd = gpd.clip(gpd.GeoSeries(rd, crs=CRS).cx[x0 - 100:x1 + 100, y0 - 100:y1 + 100], p.geometry.buffer(60).union_all().simplify(20))
    cost, info = spread(p, rd, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Raleigh", "country": "United States", "centre": [35.78, -78.64], "year": 2026, "currency": "USD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Raleigh: tax ${summary['tax_total'] / 1e6:,.0f}M on {len(p):,} lots; budget spread ${info['total'] / 1e6:,.0f}M "
          f"(streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero; "
          f"homes {p['homes'].sum():,.0f}")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
