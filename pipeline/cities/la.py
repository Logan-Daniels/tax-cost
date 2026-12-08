"""Los Angeles: every parcel in the City (LA County's parcel map, with the 2026 roll's land, improvement, fixture and
personal property values less exemptions; under Proposition 13 every parcel pays the same 1% general levy, so the
City's General Fund property tax follows the net value), against the City's General Fund appropriations, spread as in
DECISIONS.md.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.la_fetch   # once, about 20 minutes
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.la
"""
from __future__ import annotations

import glob
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "la", 2229  # NAD83 / California zone 5 (US feet), as the County draws it; converted to metres below
METRIC = 32611  # WGS 84 / UTM zone 11N
DIR = RAW / SLUG
ROADS = "https://services.arcgis.com/RmCCgQtiZLDCtblq/arcgis/rest/services/eGIS_Addressing_ROAD_LINES/FeatureServer/0/query"
# Property tax: the FY2025-26 adopted General Fund's, $3,011.7 million (property tax $2,839.1 million and the former CRA
# increment $172.6 million; the City's 2025-26 Budget Summary Booklet). Costs: the FY2024-25 General Fund (City open
# budget, the latest with each department's General Fund appropriation; the 2025-26 books split departments only for
# all funds, or by share of unrestricted revenue, a different measure): appropriations $9,383 million, less the tax and revenue anticipation notes
# ($1,431 million, borrowed and repaid within the year) and the unappropriated balance ($338 million). Street Services,
# Transportation, Street Lighting, Engineering and Sanitation along the streets; Recreation and Parks, Capital
# Finance Administration (debt) and capital improvements over all lots; the rest over taxed lots with buildings.
# The schools (LAUSD), Water and Power, the airports and the port are outside the fund.
CITY_TAX = 3_011.7e6
TOTAL, LEFT_OUT = 9_383.0, 1_431.0 + 338.0
STREETS = 208.0 + 217.0 + 51.0 + 121.0 + 417.0
EVERY_LOT = 290.0 + 212.0 + 24.0
CLASS = {"houses": "houses", "apartments": "multi", "condos": "multi", "commercial": "commercial", "industrial": "industrial",
         "vacant": "vacant", "exempt": "public", "other": "other"}
LABELS = {"houses": "Houses (one to three units)", "apartments": "Apartment buildings (four or more units)", "condos": "Condominiums",
          "commercial": "Commercial, offices and hotels", "industrial": "Industrial", "vacant": "Vacant land",
          "exempt": "Exempt (public, institutional, nonprofit)", "other": "Recreation, farms and other"}


def group(code: str) -> str:
    c = str(code or "")
    if len(c) >= 4 and c[3] == "V":
        return "vacant"
    if c.startswith("0") and len(c) >= 4 and c[3] == "C":
        return "condos"
    if c[:2] in ("01", "02", "03", "08"):
        return "houses"
    if c[:2] in ("04", "05"):
        return "apartments"
    if c[:1] in ("1", "2"):
        return "commercial"
    if c[:1] == "3":
        return "industrial"
    return "other"


def roads() -> gpd.GeoSeries:
    f = DIR / "roads.geojson"
    if not f.exists():
        feats, off = [], 0
        while True:
            r = requests.get(ROADS, timeout=300, params={"where": "(LCity_L='Los Angeles' OR LCity_R='Los Angeles') AND Type IN ('Minor', 'Primary', 'Secondary', 'Alley', 'Highway', 'Unpaved Road')",
                                                          "outFields": "Type", "outSR": 4326, "f": "geojson", "resultOffset": off,
                                                          "resultRecordCount": 2000, "orderByFields": "OBJECTID"})
            r.raise_for_status()
            got = r.json().get("features", [])
            feats += got
            if len(got) < 2000:
                break
            off += len(got)
        f.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return gpd.read_file(f).to_crs(METRIC).geometry


def density(p: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Each parcel's dwelling units (on residential parcels: commercial "units" are storefronts and suites) and floor
    area (m²), over all its buildings: the first from the parcel layer, buildings two to five from
    data/raw/la/extra_buildings.parquet (the 172,205 parcels countywide with a second building)."""
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0) if c in p else pd.Series(0.0, index=p.index)  # noqa: E731
    units, sqft = num("Units1"), num("SQFTmain1")
    f = RAW / "la" / "extra_buildings.parquet"
    if f.exists():
        x = pd.read_parquet(f).drop_duplicates("AIN").set_index("AIN")
        for i in (2, 3, 4, 5):
            units = units + p["AIN"].map(pd.to_numeric(x[f"Units{i}"], errors="coerce")).fillna(0).values
            sqft = sqft + p["AIN"].map(pd.to_numeric(x[f"SQFTmain{i}"], errors="coerce")).fillna(0).values
    homes = units.where(p["UseType"].astype(str).eq("Residential"), 0.0)
    return homes, sqft * 0.092903


def lots() -> tuple[gpd.GeoDataFrame, dict]:
    p = pd.concat([gpd.read_parquet(f) for f in sorted(glob.glob(str(DIR / "parcels" / "part_*.parquet")))], ignore_index=True)
    p = gpd.GeoDataFrame(p, geometry="geometry", crs=4326).to_crs(METRIC)
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    p["value"] = num("Roll_LandValue") + num("Roll_ImpValue") + num("Roll_FixtureValue") + num("Roll_PersPropValue")
    exempt = num("Roll_HomeOwnersExemp") + num("Roll_RealEstateExemp") + num("Roll_PersPropExemp") + num("Roll_FixtureExemp")
    p["net"] = (p["value"] - exempt).clip(lower=0)
    p["land"] = num("Roll_LandValue")
    p["built"] = num("Roll_ImpValue") > 0
    p["group"] = p["UseCode"].map(group)
    p["desc"] = p["UseDescription"].fillna("").astype(str)
    p["homes"], p["floor"] = density(p)
    # floor space by use (common.FLOOR_USES), each parcel's (condominium units are parcels of their own, so a tower's homes
    # and its commercial condominiums add up on its lot): residential parcels' floor is homes; the rest by the use description
    d = p["desc"].str.lower()
    cat = np.select([p["UseType"].astype(str).eq("Residential"), d.str.contains("office|professional"), d.str.contains("hotel|motel"),
                     d.str.contains("warehous|storage|manuf|industrial|lumber|mineral"), d.str.contains("parking"),
                     d.str.contains("store|shop|restaurant|market|bank|service|auto|commercial|supermarket|theat")],
                    ["f_res", "f_off", "f_hot", "f_ind", "f_par", "f_ret"], "f_oth")
    for k in ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"):
        p[k] = np.where(cat == k, p["floor"], 0.0)
    # condominium units are drawn as copies of their building's lot, stacked: one lot per outline, the units' values summed
    p["key"] = p.geometry.normalize().to_wkb(hex=True)
    n = p.groupby("key")["AIN"].transform("size")
    p.loc[(n > 1) & p["group"].isin(["houses", "condos", "apartments"]), "group"] = "condos"
    agg = p.groupby("key").agg(desc=("desc", "first"), value=("value", "sum"), net=("net", "sum"), land=("land", "sum"), built=("built", "any"),
                               homes=("homes", "sum"), floor=("floor", "sum"), group=("group", lambda g: g.mode().iat[0]),
                               **{k: (k, "sum") for k in ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth")})
    p = gpd.GeoDataFrame(agg, geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=METRIC).reset_index(drop=True)
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    p["tax"] = p["net"] * CITY_TAX / p["net"].sum()
    p.loc[p["tax"] <= 0, "group"] = "exempt"
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & (p["group"] != "vacant")
    return p, {"parcels": int(len(p)), "net_value": float(p["net"].sum())}


def build() -> None:
    p, roll = lots()
    spend = {"streets": STREETS * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TOTAL - LEFT_OUT - STREETS - EVERY_LOT) * 1e6}
    cost, info = spread(p, roads(), spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["bal"] = p["tax"] - p["cost"]
    p = p.drop(columns=["net"]).rename(columns={"bal": "net"})
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Los Angeles", "country": "United States", "centre": [34.0522, -118.2437], "year": 2026, "currency": "USD"}
    write_grid(g, METRIC, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": LEFT_OUT * 1e6,
               "left_out_note": "short-term borrowing repaid within the year and the unappropriated balance", "roll": roll,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Los Angeles: {len(p):,} parcels, City tax ${p['tax'].sum() / 1e6:,.0f}M; budget spread ${info['total'] / 1e6:,.0f}M "
          f"(streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
