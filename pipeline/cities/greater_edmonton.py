"""Greater Edmonton on one map: Edmonton with the suburbs that publish open assessment rolls, St. Albert and Leduc, each
with its own 2026 property tax and spending, spread over its own lots and streets and scaled to its own tax, so each
still adds up to zero. Strathcona County publishes residential assessments only, and the other neighbours none, so
they are left out.

- Edmonton: edmonton.py's lots, budget and streets.
- St. Albert: the City's 2026 PropertyInfo parcels (alberta_fetch.py); the municipal tax is each taxable parcel's
  assessed value times its class's municipal rate (the 2026 levy, $151,669,100, split 79.9% residential and 20.1%
  non-residential by policy over the finalized 2025 roll: about 8.38 and 13.35 mills), scaled to the levy; education and
  seniors' housing requisitions left out. Costs: the Approved Financial Plan + 2026 Budget's consolidated operating
  budget ($230.0 million without utilities): public works along the streets (its transit, about $15 million going by St.
  Albert Transit's $14.6 million direct operating cost in 2024, over taxed lots with buildings, as Edmonton's transit
  is); community and recreation services and corporate financing over all lots; the rest over taxed lots with
  buildings.
- Leduc: the City's address points with their 2026 assessments (residential and non-residential), each drawn as a square
  of its lot area, as Edmonton's are; the municipal tax at the 2026 rates, 0.006775 residential and 0.010137
  non-residential. Costs: the 2026 Approved Budget Binder by department ($107 million without utility services):
  public services and engineering along the streets; recreation, culture and debt repayment over all lots; the rest
  (fire and ambulance, enforcement and the RCMP, facility, fleet and transit, administration, planning, the library) over
  taxed lots with buildings.

Homes come from the 2021 census by dissemination area; the suburbs' streets from OpenStreetMap.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.alberta_fetch   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.greater_edmonton
"""
from __future__ import annotations

import json
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely

from ..common import classify, RAW, WEB, census_homes, grid, groups_table, spread, statcan_das, write_grid, write_json
from . import edmonton as E

SLUG, CRS = "greater-edmonton", E.CRS
LABELS = {"houses": "Houses", "condos": "Condominiums and townhouses", "apartments": "Apartment buildings", "commercial": "Commercial",
          "industrial": "Industrial", "exempt": "Exempt and public land", "vacant": "Vacant land", "farm": "Farmland", "other": "Other"}
CLASS = {"houses": "houses", "condos": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial", "exempt": "public",
         "vacant": "vacant", "farm": "other", "other": "other"}
ST_ALBERT = {"levy": 151_669_100, "res": 0.79904 * 151_506_658 / 14_447_009_610, "nonres": 0.20096 * 151_506_658 / 2_280_548_970,
             "streets": 52.925e6 - 15.0e6, "every_lot": (33.936 + 46.839) * 1e6, "taxed_lot": (1.161 + 2.171 + 30.830 + 47.959 + 14.160 + 15.0) * 1e6}
LEDUC = {"res": 0.006775, "nonres": 0.010137, "streets": (11.974508 + 5.219081) * 1e6, "every_lot": (8.906214 + 2.567747 + 5.187999 + 0.150619) * 1e6,
         "taxed_lot": (0.643712 + 2.916028 + 10.730120 + 11.882642 + 0.382128 + 10.896858 + 1.991221 + 13.542007 + 0.352766 + 13.322436 + 4.544665 + 1.658652) * 1e6}
INDUSTRIAL_ZONES = ("IL", "IM", "IH", "IBL", "IBP")


def leduc_zone(z: str) -> str:
    """Leduc's zoning codes in words for classify()."""
    z = str(z).upper()
    return "heavy industry" if z.startswith("IH") else "light manufacturing" if z.startswith(("IL", "IBL", "IBP")) else "retail" if z.startswith("C") else "park" if z.startswith(("PS", "OS", "PR")) else z


def st_albert() -> gpd.GeoDataFrame:
    s = gpd.read_parquet(RAW / "st-albert" / "parcels.parquet").to_crs(CRS)
    d = s["Assessment_Description"].astype(str)
    s["value"] = pd.to_numeric(s["Assessed_Value"], errors="coerce").fillna(0)
    g = np.select([d.str.contains("Exempt"), d.str.contains("Vacant"), d.str.contains("Condo"), d.str.contains("Apartments"),
                   d.str.contains("Single Family|Duplex|Mobile"), d.str.contains("Industrial"), d.str.contains("Commercial"), d.str.contains("Agricultural|Farm")],
                  ["exempt", "vacant", "condos", "apartments", "houses", "industrial", "commercial", "farm"], "other")
    s["group"] = g
    s["desc"] = d
    nonres = d.str.startswith("Class 2") | s["Property_Class"].astype(str).str.startswith("Non")
    rate = np.where(nonres, ST_ALBERT["nonres"], ST_ALBERT["res"])
    s["raw"] = np.where(d.str.contains("Exempt"), 0.0, s["value"] * rate)
    s["key"] = s.geometry.normalize().to_wkb(hex=True)  # condominium units stacked on their building's outline
    agg = s.groupby("key").agg(value=("value", "sum"), raw=("raw", "sum"), desc=("desc", "first"),
                               group=("group", lambda x: "condos" if (x == "condos").any() else x.mode().iat[0]))
    out = gpd.GeoDataFrame(agg.reset_index(drop=True), geometry=s.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    out = out[out.geometry.area > 0].reset_index(drop=True)
    out["tax"] = out["raw"] * ST_ALBERT["levy"] / out["raw"].sum()
    return out


def leduc() -> gpd.GeoDataFrame:
    """Leduc's address points placed in their lots: the City's property lines are line segments, so they're joined into
    lot outlines (polygonized), and each lot sums the points inside it; a point outside every outline keeps a square of
    its recorded lot area, as Edmonton's points do. (Squares alone overlap badly: townhouse and condominium units each
    carry their complex's whole lot size.)"""
    l = gpd.read_parquet(RAW / "leduc" / "points.parquet").to_crs(CRS)
    l["value"] = pd.to_numeric(l["ASSESSED_VALUE"], errors="coerce").fillna(0)
    t = l["PROPERTY_TYPE_ASSESSMENT"].astype(str).str.upper()
    z = l["ZONING"].astype(str).str.upper()
    style = l["HOUSE_STYLE"].astype(str)
    res = t.str.startswith("RESIDENTIAL")
    l["group"] = np.select([res & style.eq("Unknown") & z.str.startswith("MU"), res, z.str.startswith(INDUSTRIAL_ZONES)],
                           ["condos", "houses", "industrial"], "commercial")
    l["raw"] = l["value"] * np.where(res, LEDUC["res"], LEDUC["nonres"])
    l["desc"] = t + " | " + z.map(leduc_zone)
    lines = gpd.read_parquet(RAW / "leduc" / "property_lines.parquet").to_crs(CRS)
    merged = shapely.union_all(lines.geometry.values)  # noded, so the segments meet at their crossings
    polys = gpd.GeoDataFrame(geometry=shapely.get_parts(shapely.polygonize([merged])), crs=CRS)
    polys = polys[(polys.geometry.area > 20) & (polys.geometry.area < 2_000_000)].reset_index(drop=True)
    j = gpd.sjoin(l[["value", "raw", "group", "desc", "LOT_SIZE_M2", "geometry"]], polys, how="left", predicate="within")
    j = j[~j.index.duplicated()]
    inside = j["index_right"].notna()
    agg = j[inside].groupby("index_right").agg(value=("value", "sum"), raw=("raw", "sum"), desc=("desc", "first"),
                                               group=("group", lambda x: "condos" if (x == "condos").sum() > 1 or (x == "condos").any() else x.mode().iat[0]))
    lots = gpd.GeoDataFrame(agg.reset_index(drop=True), geometry=polys.geometry.iloc[agg.index.astype(int)].values, crs=CRS)
    rest = j[~inside].copy()
    side = np.sqrt(pd.to_numeric(rest["LOT_SIZE_M2"], errors="coerce").fillna(400).clip(lower=25, upper=40_000))
    rest = gpd.GeoDataFrame(rest[["value", "raw", "group", "desc"]].reset_index(drop=True),
                            geometry=[shapely.box(pt.x - s / 2, pt.y - s / 2, pt.x + s / 2, pt.y + s / 2) for pt, s in zip(rest.geometry.values, side.values)], crs=CRS)
    out = pd.concat([lots, rest], ignore_index=True)
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=CRS)
    out["tax"] = out["raw"]
    print(f"  Leduc: {len(polys):,} lot outlines from the property lines; {inside.mean() * 100:.1f}% of points placed in one; {len(lots):,} lots, {len(rest):,} squares")
    return out


def osm_streets(p: gpd.GeoDataFrame, dest) -> gpd.GeoSeries:
    if not dest.exists():
        b = p.to_crs(4326).total_bounds
        q = ('[out:json][timeout:300];way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|service)$"]'
             f'({b[1]:.4f},{b[0]:.4f},{b[3]:.4f},{b[2]:.4f});out geom;')
        for attempt, url in enumerate(["https://overpass.kumi.systems/api/interpreter", "https://overpass-api.de/api/interpreter",
                                       "https://overpass.private.coffee/api/interpreter", "https://overpass-api.de/api/interpreter"]):
            try:
                r = requests.post(url, data={"data": q}, timeout=600, headers={"User-Agent": "tax-cost research (logan-daniels.com)"})
                r.raise_for_status()
                els = r.json()["elements"]
                break
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(20)
        feats = [{"type": "Feature", "properties": {}, "geometry": {"type": "LineString", "coordinates": [[x["lon"], x["lat"]] for x in el["geometry"]]}}
                 for el in els if el.get("type") == "way" and len(el.get("geometry", [])) > 1]
        dest.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    rd = gpd.read_file(dest).to_crs(CRS)
    return gpd.clip(rd, p.geometry.buffer(60).union_all().simplify(20)).geometry


def build() -> None:
    das = statcan_das("48", CRS)
    members = []
    p = E.lots()
    b = E.budget()
    members.append(("EDM", "Edmonton", p, E.streets(), {k: b[k] for k in ("streets", "every_lot", "taxed_lot")}))
    p = st_albert()
    members.append(("STA", "St. Albert", p, osm_streets(p, RAW / "st-albert" / "osm_roads.geojson"), {k: ST_ALBERT[k] for k in ("streets", "every_lot", "taxed_lot")}))
    p = leduc()
    members.append(("LED", "Leduc", p, osm_streets(p, RAW / "leduc" / "osm_roads.geojson"), {k: LEDUC[k] for k in ("streets", "every_lot", "taxed_lot")}))
    parts, out = [], []
    for code, name, p, rd, spend in members:
        p = p.reset_index(drop=True)
        if "land" not in p:
            p["land"] = 0.0
        p.loc[(p["tax"] <= 0) & ~p["group"].isin(["exempt", "vacant", "other"]), "group"] = "exempt"
        p["taxed"] = p["tax"] > 0
        p["built"] = p["built"] if "built" in p else ~p["group"].isin(["vacant"])
        p["served"] = p["taxed"] & p["built"].astype(bool) & (p["group"] != "vacant")
        p["homes"] = census_homes(p, das)
        cost, info = spread(p, rd, spend)
        k = p["tax"].sum() / cost.sum()
        p["cost"] = cost * k
        p["net"] = p["tax"] - p["cost"]
        p["cls"] = p["group"].map(CLASS).fillna("other")
        p = classify(p, other_group="other", homes_by_lot=False)  # homes are spread from census areas
        p["mun"] = code
        groups = groups_table(p, LABELS)
        for x in groups:
            x["class"] = CLASS.get(x["key"], "other")
        box = gpd.GeoSeries([p.geometry.union_all().envelope], crs=CRS).to_crs(4326).total_bounds
        out.append({"code": code, "name": name, "tax_total": float(p["tax"].sum()), "lot_ha": float(p.geometry.area.sum() / 1e4), "cost_to_tax": k,
                    "budget": {**info, **spend}, "groups": groups, "box": [round(float(v), 4) for v in box]})
        parts.append(p[[c for c in ["tax", "cost", "net", "value", "land", "cls", "group", "mun", "geometry", "homes", "sub", "f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"] if c in p]])
        houses = next((x for x in groups if x["key"] == "houses"), {})
        print(f"  {name}: {len(p):,} lots, tax ${p['tax'].sum() / 1e6:,.1f}M, spending ${info['total'] / 1e6:,.1f}M; streets {info['street_km']:,.0f} km "
              f"({info['placed_pct']:.1f}% placed); houses {houses.get('ratio') or 0:.2f}; homes {p['homes'].sum():,.0f}", flush=True)
    p = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=CRS)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Greater Edmonton", "country": "Canada", "centre": [53.55, -113.52], "year": 2026, "currency": "CAD", "heights": False,
            "all_label": f"All {len(out)} municipalities", "member_noun": "Municipality",
            "members": [{"code": x["code"], "name": x["name"], "box": x["box"]} for x in out]}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for x in groups:
        x["class"] = CLASS.get(x["key"], "other")
    total = sum(x["budget"]["total"] for x in out)
    summary = {**{k: v for k, v in meta.items() if k != "members"}, "region": True, "members": out, "tax_total": float(p["tax"].sum()),
               "budget": {"total": float(total)}, "cost_to_tax": float(p["tax"].sum() / total), "left_out": 0.0, "lot_ha": float(p.geometry.area.sum() / 1e4),
               "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()), "cells_deficit": int((g.net < 0).sum()),
               "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Greater Edmonton: {len(out)} municipalities, {len(p):,} lots, tax ${summary['tax_total'] / 1e6:,.0f}M; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")


if __name__ == "__main__":
    build()
