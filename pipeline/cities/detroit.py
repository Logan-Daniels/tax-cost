"""Detroit: every parcel's share of the City's FY2027 General City property tax levy ($177.2 million), by its
Michigan taxable value (the City's operating millage is the same on every kind of property), from the City's current
parcel file, against the FY2027 adopted General Fund, spread as in DECISIONS.md. Parcels on the special act rolls
(Neighborhood Enterprise Zone homes, industrial facilities exemptions and the like) pay specific taxes in place of the
ad valorem tax and are left at their ad valorem taxable value only if the file says they're taxable.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.detroit_fetch   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.detroit
"""
from __future__ import annotations

import json
import time

import geopandas as gpd
import pandas as pd
import requests

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "detroit", 32617  # WGS 84 / UTM zone 17N
DIR = RAW / SLUG
CITY_TAX = 177.156e6  # FY2027 General City levy: 19.8123 mills on $8,941 million taxable (the budget book's CFO memorandum, p. 45)
# FY2027 adopted General Fund, $1,560.6 million, from the FY2027 adopted budget book (detroitmi.gov, FY27 Final
# Adopted Budget Book; p. 54, General Fund by department, adopted column): Public Works ($3.4 million: its street work
# is in the Street Fund, paid by the state's gas and weight taxes, and solid waste in its own fee-funded fund) and Public
# Lighting ($19.5 million) along the streets; General Services, parks, forestry and facilities ($87.7 million) and the
# General Fund's debt repayment ($86.1 million; p. 226) over all lots; the rest, the legacy pensions ($171.2 million)
# included, over taxed lots with buildings. Schools, the library's own millage, the water and sewerage department, the
# voted debt millage's sinking fund and the county are outside the fund. (The FY2026 version counted Public Works across
# all its funds, $172.3 million, against a General Fund total; the other cities count the General Fund only.)
TOTAL, STREETS_COST, EVERY_LOT = 1_560.56, 3.42 + 19.50, 87.73 + 86.13
CLASS = {"houses": "houses", "apartments": "multi", "condos": "multi", "commercial": "commercial", "industrial": "industrial",
         "vacant": "vacant", "exempt": "public", "other": "other"}
LABELS = {"houses": "Houses and duplexes", "apartments": "Apartment buildings", "condos": "Condominiums",
          "commercial": "Commercial and offices", "industrial": "Industrial", "vacant": "Vacant land",
          "exempt": "Exempt, public, and on the special act rolls", "other": "Other"}


def group(cls: str, use: str) -> str:
    c, u = str(cls or "").upper(), str(use or "").upper()
    if "VACANT" in c or "VACANT" in u:
        return "vacant"
    if "CONDO" in u or "CONDO" in c:
        return "condos"
    if "APART" in u or u.startswith("APT"):
        return "apartments"
    if c.startswith("RESIDENTIAL"):
        return "houses"
    if c.startswith("INDUSTRIAL"):
        return "industrial"
    if c.startswith("COMMERCIAL"):
        return "commercial"
    if "EXEMPT" in c or "EXEMPT" in u:
        return "exempt"
    return "other"


def lots() -> tuple[gpd.GeoDataFrame, dict]:
    p = gpd.read_parquet(DIR / "parcels.parquet")
    p = p[p.geometry.notna()].to_crs(CRS)
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    taxable = p["tax_status"].astype(str).str.upper().eq("TAXABLE")
    p["taxable"] = num("amt_taxable_value").where(taxable, 0.0)
    p["value"], p["land"] = num("amt_assessed_value") * 2, num("amt_land_value")  # assessed value is half of market value in Michigan
    p["built"] = num("is_improved") > 0
    p["group"] = [group(c, u) for c, u in zip(p["property_class_description"], p["use_code_description"])]
    p["desc"] = p["use_code_description"].fillna("").astype(str) + " | " + p["property_class_description"].fillna("").astype(str)
    p["floor"] = num("total_floor_area") * 0.092903  # floor area, square feet to m² (the file has no dwelling counts)
    p["elev"] = p["use_code_description"].astype(str).str.upper().str.contains("ELEVATOR")  # "APT-W/ ELEVATOR"
    p["key"] = p.geometry.normalize().to_wkb(hex=True)
    agg = p.groupby("key").agg(desc=("desc", "first"), taxable=("taxable", "sum"), value=("value", "sum"), land=("land", "max"), built=("built", "any"), elev=("elev", "any"),
                               floor=("floor", "sum"),
                               group=("group", lambda s: "condos" if (s == "condos").any() else s.mode().iat[0]))
    p = gpd.GeoDataFrame(agg, geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS).reset_index(drop=True)
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    p["tax"] = p["taxable"] * CITY_TAX / p["taxable"].sum()
    p.loc[p["tax"] <= 0, "group"] = "exempt"
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & (p["group"] != "vacant")
    return p, {"lots": int(len(p)), "taxable_value": float(p["taxable"].sum())}


def streets(bounds) -> gpd.GeoSeries:
    f = DIR / "osm_roads.geojson"
    if not f.exists():
        w, s_, e, n = bounds
        q = ('[out:json][timeout:300];area["name"="Detroit"]["boundary"="administrative"]->.a;'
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
    spend = {"streets": STREETS_COST * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TOTAL - STREETS_COST - EVERY_LOT) * 1e6}
    cost, info = spread(p, streets(gpd.GeoSeries(p.geometry, crs=CRS).to_crs(4326).total_bounds), spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
    p.loc[p["cls"].eq("multi") & p["elev"], "cls"] = "tower"  # the map's mid- and high-rise apartments: elevator buildings
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Detroit", "country": "United States", "centre": [42.3314, -83.0458], "year": 2026, "currency": "USD", "heights": True}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "left_out_note": "schools, the library's millage, water and sewerage and the county are outside the General Fund", "roll": roll,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Detroit: {len(p):,} lots, City tax ${p['tax'].sum() / 1e6:,.0f}M; budget spread ${info['total'] / 1e6:,.0f}M "
          f"(streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
