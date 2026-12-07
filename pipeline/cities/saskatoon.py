"""Saskatoon: every property's share of the City's 2026 property levy, against the City's 2026 tax-supported operating
budget (civic services and the Saskatoon Police Service), spread as in DECISIONS.md.

The tax: Saskatchewan taxes a share of each property's assessed value by class (residential and multi-unit
residential 80%, commercial and industrial 85%, agricultural 55%), and The Saskatoon Property Tax Bylaw, 2026 (No. 10174)
sets the City's rate per dollar of that taxable assessment: 0.0080291 for houses, condominiums and multi-unit
residential, 0.0130842 for commercial and industrial property and 0.0116787 for agricultural (a uniform 9.1147 mills
times mill rate factors of 0.8809, 1.4355 and 1.2813). Each property's tax is scaled to the budget's 2026 property levy,
$358,552,900; the library's levy, a separate board's, is left out with the library.

Costs: the 2026/2027 Approved Detailed Operating and Capital Budget, 2026, by business line and service line ($694.6M
tax-supported: civic services $536.6M and the police $158.0M): Transportation's roads, bridges, snow and ice, street
cleaning, street lighting, engineering and transportation services along the streets; Recreation and Culture and the
arts, culture and events venues over all lots; the rest (police, fire, transit, parking, environmental health,
community support, urban planning, corporate asset management, corporate governance and finance, general expenses)
over taxed lots with buildings. Utilities, land development and the library are self-funded or separately levied and
left out.

Lots: the City's Property Assessment layer (saskatoon_fetch.py): parcels with their assessed values and property
types; condominium and other units, listed separately, are summed onto their sites. Recreational and institutional
properties (the university, hospitals, schools, churches) are treated as exempt: the layer carries no exemption flag.
Homes come from the 2021 census by dissemination area.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.saskatoon_fetch   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.saskatoon
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

from ..common import classify, RAW, WEB, census_homes, grid, groups_table, spread, statcan_das, write_grid, write_json

SLUG, CRS = "saskatoon", 32613  # WGS 84 / UTM zone 13N
DIR = RAW / SLUG
LEVY = 358_552_900
STREETS = 9.8267 + 1.2413 + 64.3363 + 19.7856 + 5.3612 + 8.6030 + 10.2196  # bridges, engineering, roads, snow, sweeping, lighting, services
EVERY_LOT = 69.9992 + 10.1699  # Recreation and Culture; Arts, Culture and Events Venues
TOTAL = 694.58
RATE = {"res": 0.80 * 0.0080291, "com": 0.85 * 0.0130842, "ag": 0.55 * 0.0116787, "exempt": 0.0}
LABELS = {"other": "Transport, utilities and other", "houses": "Houses", "condos": "Condominiums and townhouses", "apartments": "Apartment buildings (four units or more)", "commercial": "Commercial",
          "industrial": "Warehouses and industrial", "exempt": "Institutional and exempt", "vacant": "Vacant land", "farm": "Farms"}
CLASS = {"other": "other", "houses": "houses", "condos": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial", "exempt": "public",
         "vacant": "vacant", "farm": "other", "other": "other"}


def kind(t: str) -> tuple[str, str]:
    """A property type's group and its tax class."""
    t = str(t)
    if t == "Residential":
        return "houses", "res"
    if t.startswith(("Residential Condominium", "Townhouse")):
        return "condos", "res"
    if t == "Multi-Residential":
        return "apartments", "res"
    if t.startswith(("Vacant Residential", "Vacant Multi", "Condo, Undeveloped Multi")):
        return "vacant", "res"
    if t.startswith(("Vacant Commercial", "Condo, Undeveloped Commercial")):
        return "vacant", "com"
    if t.startswith("Agricultural"):
        return "farm", "ag"
    if t.startswith("Recreational / Institutional"):
        return "exempt", "exempt"
    if t.startswith("Warehouse"):
        return "industrial", "com"
    return "commercial", "com"


def lots() -> gpd.GeoDataFrame:
    p = gpd.read_parquet(DIR / "parcels.parquet").to_crs(CRS)
    u = pd.read_parquet(DIR / "units.parquet")
    val = lambda s: pd.to_numeric(s.astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce").fillna(0)  # noqa: E731
    p["value"], u["value"] = val(p["Assessed_Value"]), val(u["Assessed_Value"])
    for df in (p, u):
        k = df["Property_Type"].map(kind)
        df["group"], df["cls_tax"] = k.str[0], k.str[1]
        df["raw"] = df["value"] * df["cls_tax"].map(RATE).fillna(0)
    agg = u.groupby("Site_ID").agg(uvalue=("value", "sum"), uraw=("raw", "sum"), ugroup=("group", lambda g: g.mode().iat[0]))
    p = p.merge(agg, left_on="Site_ID", right_index=True, how="left")
    multi = p["uvalue"].notna()
    p.loc[multi, "value"] = p.loc[multi, "value"] + p.loc[multi, "uvalue"]
    p.loc[multi, "raw"] = p.loc[multi, "raw"] + p.loc[multi, "uraw"]
    p.loc[multi, "group"] = p.loc[multi, "ugroup"]
    # the roll's own words for the land use, and the special areas' names (airport, university lands, rail yards)
    area = p["Neighbourhood"].fillna("").astype(str) if "Neighbourhood" in p else ""
    p["desc"] = p["Property_Type"].fillna("").astype(str) + " | " + area.where(area.str.contains("Management Area"), "")
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    p["tax"] = p["raw"] * LEVY / p["raw"].sum()
    p["land"] = 0.0
    p["built"] = ~p["group"].isin(["vacant"])
    p.loc[(p["tax"] <= 0) & ~p["group"].isin(["vacant", "other"]), "group"] = "exempt"
    # the University of Saskatchewan's lands are institutional, though tenants' leases on them pay tax
    # (the main campus only: the university's farms, residences and the shops of Preston Crossing on its land keep their classes)
    campus = p["desc"].str.contains("U of S Lands", regex=False) & p["group"].eq("commercial") & (p.geometry.area > 50e4)
    p.loc[campus, ["group", "desc"]] = ["exempt", "University of Saskatchewan campus (institution)"]
    return p[["value", "land", "tax", "built", "group", "desc", "geometry"]]


def build() -> None:
    p = gpd.GeoDataFrame(lots(), geometry="geometry", crs=CRS)
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & (p["group"] != "vacant")
    p["homes"] = census_homes(p, statcan_das("47", CRS))
    spend = {"streets": STREETS * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TOTAL - STREETS - EVERY_LOT) * 1e6}
    rd = streets(p.to_crs(4326).total_bounds)
    rd = gpd.clip(rd, p.geometry.buffer(60).union_all().simplify(20))  # the City's own streets: those beside its lots
    cost, info = spread(p, rd, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=False)  # homes are spread from census areas: no density split
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Saskatoon", "country": "Canada", "centre": [52.13, -106.67], "year": 2026, "currency": "CAD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": (471.79 + 9.74 + 36.03) * 1e6,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Saskatoon: tax ${summary['tax_total'] / 1e6:,.1f}M on {len(p):,} lots; budget ${info['total'] / 1e6:,.0f}M (streets {info['street_km']:,.0f} km, "
          f"{info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero; homes {p['homes'].sum():,.0f}")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


def streets(bounds) -> gpd.GeoSeries:
    """The City's streets from OpenStreetMap (the municipality's own area), as for the Quebec cities."""
    import json
    import time

    import requests
    f = DIR / "osm_roads.geojson"
    if not f.exists():
        q = ('[out:json][timeout:300];way["highway"~"^(primary|secondary|tertiary|unclassified|residential|living_street|service)$"]'
             f'({bounds[1]:.4f},{bounds[0]:.4f},{bounds[3]:.4f},{bounds[2]:.4f});out geom;')  # the parcels' box; clipped to the lots in build()
        for attempt, url in enumerate(["https://overpass.kumi.systems/api/interpreter", "https://overpass-api.de/api/interpreter",
                                       "https://overpass.private.coffee/api/interpreter", "https://overpass-api.de/api/interpreter"]):
            try:
                r = requests.post(url, data={"data": q}, timeout=600, headers={"User-Agent": "tax-cost research (logan-daniels.com)"})
                r.raise_for_status()
                r.json()
                break
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(20)
        feats = [{"type": "Feature", "properties": {"highway": el["tags"].get("highway")},
                  "geometry": {"type": "LineString", "coordinates": [[pt["lon"], pt["lat"]] for pt in el["geometry"]]}}
                 for el in r.json()["elements"] if el.get("type") == "way" and len(el.get("geometry", [])) > 1]
        f.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return gpd.read_file(f).to_crs(CRS).geometry


if __name__ == "__main__":
    build()
