"""Salt Lake City: every parcel's share of the City's FY2027 property tax, against its FY2027 General Fund, spread as in
DECISIONS.md.

Utah taxes every property at one rate, but a primary residence (rentals included) on only 55% of its market value. Each
parcel's tax is its taxable value (market value, times 0.55 where the county marks it a primary residence; nothing where
it is exempt) shared out to the City's FY2027 property tax revenue, $123.8 million after the $13.5 million increase
adopted on 11 August 2026 (the library's levy is a separate body's). Costs: the Mayor's Recommended FY2027 General Fund
by department ($498.9 million; the Council adopted $498.2 million): Public Services along the streets; Public Lands and
the non-departmental transfers (debt service, capital and the like) over all lots; the rest (police, fire, justice
courts, 911 communications, the attorney, community and neighbourhoods, administration) over taxed lots with buildings.
Parcels from UGRC's Land Information Records (Salt Lake County's values); homes from the 2020 census blocks.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.utah_fetch SaltLake "Salt Lake City" salt-lake-city   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.salt_lake_city
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import classify, RAW, WEB, census_blocks, census_homes, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "salt-lake-city", 32612  # WGS 84 / UTM zone 12N
DIR = RAW / SLUG
CITY_TAX = 123_837_279
TOTAL = 498.863054
STREETS = 47.894675  # Public Services
EVERY_LOT = 34.107151 + 108.063043  # Public Lands; Non Departmental (debt service, capital and other transfers)
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_49035_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
LABELS = {"houses": "Houses", "condos": "Condominiums and townhouses on shared outlines", "apartments": "Apartment and condominium buildings", "commercial": "Commercial",
          "industrial": "Industrial", "exempt": "Exempt and public land", "vacant": "Vacant land", "farm": "Greenbelt (farm) land", "other": "Other"}
CLASS = {"houses": "houses", "condos": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial", "exempt": "public",
         "vacant": "vacant", "farm": "other", "other": "other"}


def group(c: str) -> str:
    c = str(c)
    if c.startswith("Tax Exempt"):
        return "exempt"
    if c == "Residential":
        return "houses"
    if "Apartment" in c:
        return "apartments"
    if "Industrial" in c:
        return "industrial"
    if c.startswith("Commercial"):
        return "commercial"
    if c in ("Vacant", "Undeveloped"):
        return "vacant"
    if c == "Greenbelt":
        return "farm"
    return "other"


def lots() -> gpd.GeoDataFrame:
    p = gpd.read_parquet(DIR / "parcels.parquet").to_crs(CRS)
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    p["value"], p["land"] = num("TOTAL_MKT_VALUE"), num("LAND_MKT_VALUE")
    p["built"] = p["value"] > p["land"]
    p["group"] = p["PROP_CLASS"].map(group)
    p["desc"] = p["PROP_CLASS"].fillna("").astype(str)
    exempt = p["group"].eq("exempt") | p["TAXEXEMPT_TYPE"].notna() & p["TAXEXEMPT_TYPE"].astype(str).ne("")
    p.loc[exempt, "group"] = "exempt"
    p["taxable"] = np.where(exempt, 0.0, p["value"] * np.where(p["PRIMARY_RES"].astype(str).eq("Y"), 0.55, 1.0))
    p["key"] = p.geometry.normalize().to_wkb(hex=True)  # condominium units stacked on their building's outline
    n = p.groupby("key")["PARCEL_ID"].transform("size")
    p.loc[(n > 1) & p["group"].eq("houses"), "group"] = "condos"
    agg = p.groupby("key").agg(desc=("desc", "first"), value=("value", "sum"), land=("land", "max"), taxable=("taxable", "sum"), built=("built", "any"),
                               group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    out = gpd.GeoDataFrame(agg.reset_index(drop=True), geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    out = out[out.geometry.area > 0].reset_index(drop=True)
    out["tax"] = out["taxable"] * CITY_TAX / out["taxable"].sum()
    out.loc[(out["tax"] <= 0) & ~out["group"].isin(["other", "vacant"]), "group"] = "exempt"
    return out


def streets() -> gpd.GeoSeries:
    f = DIR / "tl_roads_49035.zip"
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
    p["homes"] = census_homes(p, census_blocks("49", ("035",), CRS))
    spend = {"streets": STREETS * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TOTAL - STREETS - EVERY_LOT) * 1e6}
    rd = streets()
    x0, y0, x1, y1 = p.total_bounds
    rd = gpd.clip(gpd.GeoSeries(rd, crs=CRS).cx[x0 - 100:x1 + 100, y0 - 100:y1 + 100], p.geometry.buffer(60).union_all().simplify(20))
    cost, info = spread(p, rd, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=False)  # subgroups; transport and utilities to other
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Salt Lake City", "country": "United States", "centre": [40.76, -111.89], "year": 2026, "currency": "USD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Salt Lake City: tax ${summary['tax_total'] / 1e6:,.0f}M on {len(p):,} lots; budget spread ${info['total'] / 1e6:,.0f}M "
          f"(streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero; "
          f"homes {p['homes'].sum():,.0f}")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
