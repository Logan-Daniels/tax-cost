"""Winnipeg: every parcel's 2026 municipal property tax from the City's Assessment Parcels (with outlines, property
classes and tax status), at the 2026 municipal mill rate on Manitoba's portioned assessment, against the City's 2026
tax-supported operating budget, spread as in DECISIONS.md.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.winnipeg
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from ..common import classify, TOWER_STOREYS, RAW, WEB, fetch_to, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "winnipeg", 26914  # NAD83 / UTM zone 14N
DIR = RAW / SLUG
ROLL = DIR / "assessment_parcels.csv"
STREETS_URL = "https://data.winnipeg.ca/api/geospatial/ngsx-caav?method=export&format=GeoJSON"
MILL = 13.372 / 1000  # 2026 municipal mill rate (2026 Adopted Budget)
LEVY = 841_691_933  # 2026 property tax revenue, tax-supported operating budget
# Manitoba's prescribed portions of assessed value that are taxed, by property class
PORTION = {"RESIDENTIAL 1": 0.45, "RESIDENTIAL 2": 0.45, "RESIDENTIAL 3": 0.45, "FARM": 0.26, "FARM USE VALUE": 0.26,
           "INSTITUTIONAL": 0.65, "OTHER": 0.65, "STATUTORY RAILWAY": 0.25, "STATUTORY PIPELINE": 0.50,
           "DESIGNATED REC": 0.10, "DESIGNATED HIGHER ED": 0.65}
PAYS = ("TAXABLE", "TAXABLE SCHOOL EXEMPT", "URBAN SCHOOL EXEMPT")  # statuses that pay the municipal tax; grants in lieu don't
# 2026 Adopted Budget, tax-supported expenditures, $ millions: Public Works (roads, snow, parks and forestry), street
# lighting, the regional and local street renewal reserves and frontage-levy capital along the streets; Community
# Services (recreation, libraries and community centres), debt and finance charges and transfer to capital over all lots
STREETS = 202.456 + 14.555 + 69.070 + 82.570 + 16.716
EVERY_LOT = 109.557 + 54.237 + 3.275 - 3.066
TOTAL = 1493.261
CLASS = {"houses": "houses", "townhouses": "houses", "apartments": "multi", "condos": "multi", "commercial": "commercial",
         "industrial": "industrial", "vacant": "vacant", "exempt": "public", "farm": "other", "other": "other"}
LABELS = {"houses": "Detached and semi-detached houses, duplexes", "townhouses": "Rowhouses", "apartments": "Apartment buildings",
          "condos": "Condominiums", "commercial": "Commercial", "industrial": "Industrial", "vacant": "Vacant land",
          "exempt": "Exempt (schools, churches, parks, government)", "farm": "Farm land",
          "other": "Golf courses, railways, hydro, taxable institutions and other"}


def group(code: str, exempt: bool) -> str:
    if exempt:
        return "exempt"
    c = code[:5]
    if c in ("RESSD", "RESSS", "RESDU", "RESSU"):
        return "houses"
    if c == "RESRH":
        return "townhouses"
    if c.startswith("RES"):
        return "apartments"
    if c in ("CNAPT", "CNRES"):
        return "condos"
    if c.startswith("CN"):
        return "vacant" if c == "CNVAC" else "commercial"
    if c.startswith("CM"):
        return "commercial"
    if c.startswith("IN"):
        return "industrial"
    if c.startswith("V"):
        return "vacant"
    if c.startswith("AGRI"):
        return "farm"
    return "other"


def lots() -> tuple[gpd.GeoDataFrame, dict]:
    a = pd.read_csv(ROLL, low_memory=False)
    tax = pd.Series(0.0, index=a.index)
    for k in range(1, 6):
        cls, st = a[f"Property Class {k}"].fillna(""), a[f"Status {k}"].fillna("")
        val = pd.to_numeric(a[f"Assessed Value {k}"], errors="coerce").fillna(0)
        tax += val * cls.map(PORTION).fillna(0.65) * MILL * st.isin(PAYS)
    scale = LEVY / tax.sum()  # the budget's property tax revenue (the roll is the 2027 general assessment)
    a["tax"] = tax * scale
    a["value"] = pd.to_numeric(a["Total Assessed Value"], errors="coerce").fillna(0)
    a["exempt"] = a["tax"] <= 0
    a["storeys"] = pd.to_numeric(a["Number Floors (Condo)"], errors="coerce")  # a condominium unit's own floors (1 to 4), not its building's, so no towers come of it
    a["built"] = pd.to_numeric(a["Year Built"], errors="coerce").notna() | a["Property Use Code"].fillna("").str[:1].isin(["R", "C", "I", "P"])
    first = a.drop_duplicates("GISID").set_index("GISID")
    a["homes"] = pd.to_numeric(a["Dwelling Units"], errors="coerce").fillna(0)  # the roll's dwelling units (its living area leaves out business buildings)
    by = a.groupby("GISID").agg(tax=("tax", "sum"), value=("value", "sum"), exempt=("exempt", "all"), built=("built", "any"), storeys=("storeys", "max"),
                                homes=("homes", "sum"))
    a["code"] = a["Property Use Code"].fillna("").astype(str).str.split(" - ").str[0]
    # a parcel's use: condominium if any unit is a residential condominium, otherwise the use of its biggest taxpayer
    top = a.sort_values("tax", ascending=False).drop_duplicates("GISID").set_index("GISID")["code"]
    words = a.sort_values("tax", ascending=False).drop_duplicates("GISID").set_index("GISID")["Property Use Code"].fillna("").astype(str)
    condo = a.groupby("GISID")["code"].agg(lambda c: c.isin(["CNAPT", "CNRES"]).any())
    is_condo = condo.reindex(top.index).fillna(False).astype(bool)
    by["code"] = top.where(~is_condo, "CNAPT")
    by["group"] = [group(c, e) for c, e in zip(by["code"], by["exempt"])]
    by["desc"] = words.reindex(by.index).fillna("")
    wkt = np.array([w if isinstance(w, str) and w else None for w in first["Geometry"]], dtype=object)
    geom = gpd.GeoSeries(shapely.from_wkt(wkt), index=first.index, crs=4326)
    p = gpd.GeoDataFrame(by.join(geom.rename("geometry")), geometry="geometry", crs=4326).to_crs(CRS)
    p = p[p.geometry.notna() & ~p.geometry.is_empty].reset_index()
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p["land"], p["taxed"] = 0.0, p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & ~p["group"].isin(["vacant", "farm"])
    return p[p.geometry.area > 0].reset_index(drop=True), {"rolls": int(len(a)), "parcels": int(len(p)), "scale": float(scale)}


def build() -> None:
    p, roll = lots()
    streets = gpd.read_file(fetch_to(STREETS_URL, DIR / "road_network.geojson")).to_crs(CRS)
    spend = {"streets": STREETS * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TOTAL - STREETS - EVERY_LOT) * 1e6}
    cost, info = spread(p, streets.geometry, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=True)
    p.loc[p["cls"].eq("multi") & (p["storeys"].fillna(0) >= TOWER_STOREYS), "cls"] = "tower"  # the map's mid- and high-rise apartments
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Winnipeg", "country": "Canada", "centre": [49.8951, -97.1384], "year": 2026, "currency": "CAD", "heights": bool((g["u"] == "r").any() or (g["ut"] == "r").any())}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "left_out_note": "water and waste: separate, self-supporting utility budgets", "roll": roll,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Winnipeg: {roll['rolls']:,} rolls in {len(p):,} parcels; municipal tax ${p['tax'].sum() / 1e6:,.0f}M (roll × portion × mill "
          f"scaled {roll['scale']:.3f}); budget spread ${info['total'] / 1e6:,.0f}M (streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); "
          f"cost to tax {k:.3f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
