"""San Francisco: every parcel's share of the City's FY2026-27 property tax, from the Assessor's secured roll (closed
roll 2025: land, improvement, fixtures and personal property values less exemptions; under Proposition 13 every
parcel pays the same 1% general levy on its assessed value, so the City's General Fund share follows the net value),
on the City's parcels (condominium units on their map lot), against the FY2026-27 General Fund, spread as in
DECISIONS.md.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.sf
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio

from ..common import classify, RAW, TOWER_STOREYS, WEB, fetch_to, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "sf", 7131  # NAD83(2011) / San Francisco CS13, metres
DIR = RAW / SLUG
STREETS_URL = "https://data.sf.gov/api/geospatial/3psu-pn9h?method=export&format=GeoJSON"
# FY2026-27 General Fund (the City's open budget, data.sf.gov xdgd-c79v, fiscal year 2027), $ millions: property taxes
# $2,407.0 million (current year $1,654.4 million, other property tax $741.6 million, supplementals $11.0 million);
# spending $6,181.1 million: Public Works ($145.5 million) along the streets, Recreation and Park ($148.6 million) over all
# lots, the rest over taxed lots with buildings. The schools (SFUSD) and the enterprises (the airport, the Public
# Utilities Commission, SFMTA, the port) are outside the fund. (FY2025-26: $2,437 million and $5,772.3 million.)
CITY_TAX = 2_407.0e6
TOTAL, STREETS, EVERY_LOT = 6_181.1, 145.5, 148.6
CLASS = {"houses": "houses", "apartments": "multi", "condos": "multi", "commercial": "commercial", "industrial": "industrial",
         "vacant": "vacant", "exempt": "public", "other": "other"}
LABELS = {"houses": "Houses and flats (up to three units)", "apartments": "Apartment buildings (four or more units)", "condos": "Condominiums",
          "commercial": "Commercial, offices and hotels", "industrial": "Industrial", "vacant": "Vacant land",
          "exempt": "Exempt (public, institutional, nonprofit)", "other": "Other"}


def group(use: str, cls: str, units: float) -> str:
    u, c = str(use or ""), str(cls or "")
    if c.startswith("Z"):
        return "condos"
    if u == "SRES" or (u == "MRES" and units <= 3):
        return "houses"
    if u == "MRES":
        return "apartments"
    if u.startswith("COM"):
        return "commercial"
    if u.startswith("IND"):
        return "industrial"
    if u.startswith("VAC") or c.startswith("V"):
        return "vacant"
    return "other"


def lots() -> tuple[gpd.GeoDataFrame, dict]:
    r = pd.read_csv(DIR / "roll_2025.csv", dtype=str)
    num = lambda c: pd.to_numeric(r[c], errors="coerce").fillna(0)  # noqa: E731
    r["value"] = num("assessed_land_value") + num("assessed_improvement_value") + num("assessed_fixtures_value") + num("assessed_personal_property_value")
    r["net"] = (r["value"] - num("homeowner_exemption_value") - num("misc_exemption_value")).clip(lower=0)
    r["land"] = num("assessed_land_value")
    r["units"] = num("number_of_units")
    st = pd.read_csv(DIR / "roll_2025_stories.csv", dtype=str)  # the roll's number_of_stories, fetched on its own; a few are impossible (999)
    storeys = pd.to_numeric(st["number_of_stories"], errors="coerce").where(lambda v: v <= 80)
    r["storeys"] = r["parcel_number"].map(dict(zip(st["parcel_number"], storeys)))
    r["built"] = num("assessed_improvement_value") > 0
    # density: dwelling units on residential records (a built single-family or condominium record is at least one
    # home; hotel rooms and commercial units are left out), and building area from the roll (property_area, fetched on
    # its own like the storeys), square feet to m²
    sres, mres = r["use_code"].eq("SRES"), r["use_code"].eq("MRES")
    r["homes"] = np.where(mres, r["units"], np.where(sres & r["built"], r["units"].clip(lower=1), 0.0))
    ar = pd.read_csv(DIR / "roll_2025_area.csv", dtype=str)
    r["floor"] = r["parcel_number"].map(dict(zip(ar["parcel_number"], pd.to_numeric(ar["property_area"], errors="coerce")))).fillna(0) * 0.092903
    r["group"] = [group(u, c, n) for u, c, n in zip(r["use_code"], r["property_class_code"], r["units"])]
    r["desc"] = r["use_definition"].fillna("").astype(str)
    parcels = pyogrio.read_dataframe(DIR / "parcels.geojson", columns=["blklot", "mapblklot", "active"])
    parcels = parcels[parcels["active"].astype(str).str.lower() == "true"]
    to_map = dict(zip(parcels["blklot"], parcels["mapblklot"]))
    r["map"] = r["parcel_number"].map(to_map)
    placed = r["map"].notna()
    by = r[placed].groupby("map").agg(desc=("desc", "first"), net=("net", "sum"), value=("value", "sum"), land=("land", "sum"), built=("built", "any"), units=("units", "sum"), storeys=("storeys", "max"),
                                      homes=("homes", "sum"), floor=("floor", "sum"),
                                      group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    shapes = parcels.drop_duplicates("mapblklot").set_index("mapblklot")
    shapes = shapes[shapes.index.isin(by.index) | (shapes["blklot"] == shapes.index)]  # map lots, with or without a roll record
    p = gpd.GeoDataFrame(shapes[["geometry"]].join(by), geometry="geometry", crs=4326).to_crs(CRS)
    p = p.fillna({"net": 0.0, "value": 0.0, "land": 0.0, "built": False, "units": 0.0, "group": "exempt"})
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    p["tax"] = p["net"] * CITY_TAX / p["net"].sum()
    p.loc[p["tax"] <= 0, "group"] = "exempt"
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"].astype(bool) & (p["group"] != "vacant")
    info = {"roll_records": int(len(r)), "placed_pct": float(r.loc[placed, "net"].sum() / r["net"].sum() * 100), "lots": int(len(p)),
            "net_value": float(r["net"].sum())}
    return p, info


def build() -> None:
    p, roll = lots()
    streets = gpd.read_file(fetch_to(STREETS_URL, DIR / "streets.geojson")).to_crs(CRS)
    if "active" in streets.columns:
        streets = streets[streets["active"].astype(str).str.lower() == "true"]
    if "classcode" in streets.columns:  # leave out the freeways (Caltrans)
        streets = streets[streets["classcode"].astype(str) != "1"]
    spend = {"streets": STREETS * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TOTAL - STREETS - EVERY_LOT) * 1e6}
    cost, info = spread(p, streets.geometry, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net_bal"] = p["tax"] - p["cost"]
    p = p.drop(columns=["net"]).rename(columns={"net_bal": "net"})
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
    p.loc[p["cls"].eq("multi") & (p["storeys"].fillna(0) >= TOWER_STOREYS), "cls"] = "tower"  # the map's mid- and high-rise apartments
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "San Francisco", "country": "United States", "centre": [37.7749, -122.4194], "year": 2026, "currency": "USD", "heights": bool((g["u"] == "r").any() or (g["ut"] == "r").any())}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "left_out_note": "the schools and the enterprises are outside the General Fund", "roll": roll,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"San Francisco: {roll['roll_records']:,} roll records, {roll['placed_pct']:.1f}% of the net value placed, {len(p):,} lots; City tax "
          f"${p['tax'].sum() / 1e6:,.0f}M; budget spread ${info['total'] / 1e6:,.0f}M (streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); "
          f"cost to tax {k:.3f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
