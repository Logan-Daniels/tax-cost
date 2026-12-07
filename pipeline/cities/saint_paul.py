"""Saint Paul: every parcel's share of the City's 2026 property tax levy (the General Fund, debt service and the Library
Agency; the Port Authority's levy left out with the Port Authority), against what it pays for, spread as in DECISIONS.md.

Minnesota taxes each property's net tax capacity, its market value times a class rate, at each local government's rate,
so the City's tax falls on each parcel in proportion to its tax capacity (the Metropolitan Council's regional parcel
layer, Ramsey County's values): shared out to the 2026 adopted levy for the General Fund ($179.9M), debt service ($26.2M)
and the library ($23.2M), $229.4 million. Costs: the 2026 adopted General Fund by department ($407.6M) with the library
($23.1M) and debt service: Public Works along the streets; Parks and Recreation and debt service over all lots; the rest
(police, fire, safety and inspections, the library, administration) over taxed lots with buildings. Ramsey County counts
each parcel's dwelling units, so homes come from the roll.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.metc_fetch "Saint Paul" 4 saint-paul   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.saint_paul
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "saint-paul", 32615  # WGS 84 / UTM zone 15N
DIR = RAW / SLUG
LEVY = (179.934328 + 26.240681 + 23.2) * 1e6
SPEND = {"streets": 45.10944e6, "every_lot": (52.748877 + 26.240681) * 1e6, "taxed_lot": (407.619041 - 45.10944 - 52.748877 + 23.142693) * 1e6}
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_27123_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
LABELS = {"houses": "Houses, duplexes, triplexes and townhouses", "condos": "Condominiums and co-operatives", "apartments": "Apartment buildings",
          "commercial": "Commercial", "industrial": "Industrial", "exempt": "Exempt and public land", "vacant": "Vacant land", "other": "Railways, utilities and other"}
CLASS = {"houses": "houses", "condos": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial", "exempt": "public",
         "vacant": "vacant", "other": "other"}


def group(u: str) -> str:
    u = str(u).upper()
    if u in ("", "NONE", "NAN") or u.startswith("5E") or "EXEMPT" in u:  # no use class: public land (City, County, State, federal)
        return "exempt"
    if "UNIMPROVED" in u or "VACANT" in u or u.startswith("4B4"):
        return "vacant"
    if "APARTMENT" in u or u.startswith(("4D", "4C4")):
        return "apartments"
    if "RESIDENTIAL" in u or "LAND TRUST" in u:
        return "houses"
    if "INDUSTRIAL" in u:
        return "industrial"
    if "COMMERCIAL" in u:
        return "commercial"
    return "other"


def lots() -> gpd.GeoDataFrame:
    p = gpd.read_parquet(DIR / "parcels.parquet").to_crs(CRS)
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    p["value"], p["land"], p["ntc"] = num("EMV_TOTAL"), num("EMV_LAND"), num("TAX_CAPAC")
    p["homes"] = num("NUM_UNITS")
    p["built"] = num("EMV_BLDG") > 0
    p["group"] = p["USECLASS1"].map(group)
    p["desc"] = p["USECLASS1"].fillna("").astype(str)
    exempt = p["TAX_EXEMPT"].astype(str).eq("Y")
    p.loc[exempt, "group"] = "exempt"
    p.loc[exempt, "ntc"] = 0.0
    p["key"] = p.geometry.normalize().to_wkb(hex=True)  # condominium units stacked on their building's outline
    n = p.groupby("key")["COUNTY_PIN"].transform("size")
    p.loc[(n > 1) & p["group"].eq("houses"), "group"] = "condos"
    p.loc[~p["group"].isin(["houses", "condos", "apartments"]), "homes"] = 0.0
    agg = p.groupby("key").agg(desc=("desc", "first"), value=("value", "sum"), land=("land", "max"), ntc=("ntc", "sum"), built=("built", "any"), homes=("homes", "sum"),
                               group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    out = gpd.GeoDataFrame(agg.reset_index(drop=True), geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    out = out[out.geometry.area > 0].reset_index(drop=True)
    out["tax"] = out["ntc"] * LEVY / out["ntc"].sum()
    out.loc[(out["tax"] <= 0) & ~out["group"].isin(["vacant", "other"]), "group"] = "exempt"
    return out


def streets() -> gpd.GeoSeries:
    f = DIR / "tl_roads_27123.zip"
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
    spend = SPEND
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
    meta = {"slug": SLUG, "name": "Saint Paul", "country": "United States", "centre": [44.95, -93.10], "year": 2026, "currency": "USD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Saint Paul: tax ${summary['tax_total'] / 1e6:,.0f}M on {len(p):,} lots; streets {info['street_km']:,.0f} km ({info['placed_pct']:.1f}% placed); "
          f"{len(g):,} squares, {summary['cells_surplus']:,} above zero; homes {p['homes'].sum():,.0f}")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
