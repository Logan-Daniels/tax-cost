"""Quebec cities from the province's open data: the 2026 assessment roll for every municipality (Ministère des Affaires
municipales et de l'Habitation, MAMH: each unit as a point, with its values, land area, use, dwellings, non-residential
class and exemptions), each city's 2026 general property tax rates and revenue by category (MAMH, données
prévisionnelles 2026, section S57) and its 2025 spending by function (MAMH, données réelles 2025, section S12).

The roll has points, not lot outlines, so each unit is drawn as a square of its own land area around its point; at
the scale of a hectare that's close enough, and it keeps large lots spread over the squares they cover.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.quebec quebec laval gatineau longueuil sherbrooke
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely

from ..common import classify, cubf_text, RAW, TOWER_STOREYS, WEB, grid, groups_table, spread, write_grid, write_json, fill_land

DIR = RAW / "quebec"
CRS = 32198  # NAD83 / Quebec Lambert
DP = DIR / "Donn__es-pr__visionnelles-non-audit__es-2026-SimpleOccurrence.csv"
REAL = DIR / "Donn__es-r__elles-2025-SimpleOccurrence.csv"
CITIES = {"quebec": ("23027", "Québec", [46.8139, -71.2080]), "laval": ("65005", "Laval", [45.6066, -73.7124]),
          "gatineau": ("81017", "Gatineau", [45.4765, -75.7013]), "longueuil": ("58227", "Longueuil", [45.5312, -73.5181]),
          "sherbrooke": ("43027", "Sherbrooke", [45.4042, -71.8929]), "trois-rivieres": ("37067", "Trois-Rivières", [46.3432, -72.5477]),
          "saguenay": ("94068", "Saguenay", [48.4280, -71.0686])}
# the share of a unit's value taxed as non-residential, by the roll's class (the top of each class's range)
NR_SHARE = {"1A": .005, "1B": .01, "1C": .02, "02": .04, "03": .08, "04": .15, "05": .30, "06": .50, "07": .70, "08": .95,
            "09": 1.0, "10": 1.0, "11": 1.0, "12": 1.0, "13": 1.0}
# general property tax categories in section S57: value (A), rate per $100 (B) and revenue (C) by item
CATS = {"residual": "01726", "nonres": "01728", "industrial": "01729", "vacant_nr": "01731", "vacant": "01732", "six": "02285"}
FUNCTIONS = {"admin": "00561", "safety": "00562", "transport": "00563", "hygiene": "00564", "health": "00565", "planning": "00566",
             "leisure": "00567", "financing": "00569"}
CLASS = {"houses": "houses", "plexes": "multi", "apartments": "multi", "condos": "multi", "commercial": "commercial", "industrial": "industrial",
         "vacant": "vacant", "exempt": "public", "farm": "other", "other": "other"}
LABELS = {"houses": "Houses and duplexes (one or two dwellings)", "plexes": "Plexes (three to five dwellings)",
          "apartments": "Apartment buildings (six or more dwellings)", "condos": "Condominiums", "commercial": "Commercial and services",
          "industrial": "Industrial", "vacant": "Vacant land", "exempt": "Exempt (public, institutional, parks)", "farm": "Farm land",
          "other": "Transport, utilities, recreation and other"}



CAP = 400 * 400  # m²: the largest square drawn around a point; the rest of a larger unit's land is filled in around it
SDA_FILE = RAW / "quebec" / "SDA" / "SDA.gpkg"  # Quebec's administrative boundaries, 1:20,000 (MRNF, CC-BY 4.0)
OSM_QC = RAW / "quebec" / "quebec-osm.shp.zip"  # Geofabrik's OpenStreetMap extract for Quebec
WATER = RAW / "quebec" / "water.gpkg"


def water_file():
    """OpenStreetMap's water polygons for Quebec, copied once out of the extract into a GeoPackage, which is spatially
    indexed, so each municipality reads only the water around it."""
    if not WATER.exists():
        if not OSM_QC.exists():
            return None
        w = gpd.read_file(f"zip://{OSM_QC}!gis_osm_water_a_free_1.shp", columns=["fclass"])
        w.to_file(WATER, driver="GPKG", layer="water")
    return WATER


def land(code: str):
    """A municipality's land: its limits from Quebec's administrative boundaries, less OpenStreetMap's water (the
    St. Lawrence, rivers and lakes), so a shoreline farm's land is filled in behind it, not on the river."""
    if not SDA_FILE.exists():
        return None
    m = gpd.read_file(SDA_FILE, layer="munic_s", where=f"MUS_CO_GEO = '{code}'")
    if m.empty:
        return None
    shape = shapely.union_all(shapely.make_valid(shapely.force_2d(m.to_crs(CRS).geometry.values)))
    wf = water_file()
    if wf is not None:
        box = tuple(gpd.GeoSeries([shape.envelope], crs=CRS).to_crs(4326).total_bounds)
        w = gpd.read_file(wf, layer="water", bbox=box)
        if len(w):
            shape = shape.difference(shapely.union_all(shapely.make_valid(w.to_crs(CRS).geometry.values)))
    return shape

def finance(code: str) -> tuple[dict, dict]:
    dp = pd.read_csv(DP, encoding="utf-8-sig", low_memory=False, dtype=str)
    row = dp[dp["cod_geo"].str.lstrip("0") == code.lstrip("0")].iloc[0]
    num = lambda c: float(str(row.get(c, "") or "0").replace(",", ".") or 0) if str(row.get(c, "")).strip() not in ("", "nan") else 0.0  # noqa: E731
    cats = {k: {"value": num(f"CPALA{v}"), "rate": num(f"CPALB{v}") / 100, "revenue": num(f"CPALC{v}")} for k, v in CATS.items()}
    real = pd.read_csv(REAL, encoding="utf-8-sig", low_memory=False, dtype=str)
    r = real[real["cod_geo"].str.lstrip("0") == code.lstrip("0")].iloc[0]
    fn = {k: float(str(r.get(f"CRAIX{v}", "0") or "0").replace(",", ".")) if str(r.get(f"CRAIX{v}", "")).strip() not in ("", "nan") else 0.0
          for k, v in FUNCTIONS.items()}
    return cats, fn


def group(cubf: str, units: float, stacked: bool, exempt: bool) -> str:
    c = str(cubf or "")
    if exempt:
        return "exempt"
    if c.startswith("1"):
        if stacked and units <= 1:
            return "condos"
        return "houses" if units <= 2 else "plexes" if units <= 5 else "apartments"
    if c[:1] in ("2", "3"):
        return "industrial"
    if c[:1] in ("5", "6"):
        return "commercial"
    if c[:1] == "8":
        return "farm"
    if c[:1] == "9":
        return "vacant"
    return "other"


def lots(code: str, cats: dict) -> tuple[gpd.GeoDataFrame, dict]:
    pts = gpd.read_parquet(DIR / "qc_points.parquet")
    pts = pts[pts["code_mun"] == code][["mat18", "geometry"]].copy()
    pts["geometry"] = shapely.force_2d(pts.geometry.centroid.values)
    u = pd.read_parquet(DIR / "qc_units.parquet")
    u = u[u["code_mun"] == code].copy()
    rf = pd.read_parquet(DIR / "qc_repar.parquet")
    rf = rf[(rf["code_mun"] == code) & (rf["rl0504e"] == "I") & (rf["rl0504f"] == "2")]
    exempt_amt = pd.to_numeric(rf["rl0504d"], errors="coerce").groupby(rf["mat18"]).sum()
    num = lambda c: pd.to_numeric(u[c], errors="coerce").fillna(0)  # noqa: E731
    u["value"], u["land"], u["area"], u["units"] = num("rl0404a"), num("rl0402a"), num("rl0302a"), num("rl0311a")
    u["storeys"] = num("rl0306a")
    u["floor"] = num("rl0308a")  # the roll's floor area (aire d'étages), m²
    u["taxable"] = (u["value"] - u["mat18"].map(exempt_amt).fillna(0)).clip(lower=0)
    u["nr"] = u["rl0502a"].map(NR_SHARE).fillna(0.0)
    u["vacant"] = u["rl0501a"].astype(str) == "1"
    u["six"] = u["units"] >= 6
    raw = {"residual": np.where(u["vacant"], 0, u["taxable"] * (1 - u["nr"]) * ~u["six"]),
           "six": np.where(u["vacant"], 0, u["taxable"] * (1 - u["nr"]) * u["six"]),
           "nonres": np.where(u["vacant"], 0, u["taxable"] * u["nr"]),
           "vacant": np.where(u["vacant"] & (u["nr"] == 0), u["taxable"], 0),
           "vacant_nr": np.where(u["vacant"] & (u["nr"] > 0), u["taxable"], 0)}
    revenue = {k: cats[k]["revenue"] for k in raw}
    revenue["nonres"] += cats["industrial"]["revenue"]  # an industrial rate, where there is one, goes with the non-residential
    # the residential sub-category is usually buildings of six dwellings or more; where its taxable value is far from
    # theirs (Sherbrooke's covers almost all housing), or there's none, the two residential rates are taken together
    six_ok = cats["six"]["value"] > 0 and 0.5 <= raw["six"].sum() / cats["six"]["value"] <= 2
    if revenue["six"] == 0 or not six_ok:
        raw["residual"], raw["six"] = raw["residual"] + raw["six"], raw["six"] * 0
        revenue["residual"], revenue["six"] = revenue["residual"] + revenue["six"], 0.0
    if revenue["vacant_nr"] == 0:
        raw["vacant"], raw["vacant_nr"] = raw["vacant"] + raw["vacant_nr"], raw["vacant_nr"] * 0
    u["tax"] = 0.0
    for k, base in raw.items():  # each category's value at its rate, scaled to the category's budgeted revenue
        if revenue[k] > 0 and base.sum() > 0:
            u["tax"] += base * revenue[k] / base.sum()
    p = pts.merge(u, on="mat18", how="inner")
    xy = gpd.GeoSeries(p.geometry.values, crs=pts.crs).to_crs(CRS)
    key = xy.x.round(1).astype(str) + "," + xy.y.round(1).astype(str)
    stacked = key.map(key.value_counts()) > 2  # three or more units at one point: condominiums
    # some condominium complexes give several units a copy of the whole common lot's area at the complex's one point
    # (195 units at one Laval point claimed 201 ha), which would draw, and charge, the land once per copy: at points of
    # three or more units, a land area of 1,000 m2 or more carried by several units counts once; the copies keep their taxes
    # (each building's units can carry its lot's area, a few m2 apart): large areas within 1% of each other at a point count once
    big = stacked & (p["area"] >= 1000)
    copies = []
    for _, g in p.loc[big, "area"].groupby(key[big]):
        first = None
        for i, v in g.sort_values().items():
            if first is not None and v <= first * 1.01:
                copies.append(i)
            else:
                first = v
    p.loc[copies, "area"] = 0.0
    # and copies at points of their own (a complex's buildings each geocoded apart): matching large areas close together count once
    from ..common import fold_point_copies
    apart = fold_point_copies(gpd.GeoSeries(xy.values, index=p.index, crs=CRS), p["area"])
    p.loc[apart, "area"] = 0.0
    p["group"] = [group(c, n, s, t <= 0) for c, n, s, t in zip(p["rl0105a"], p["units"], stacked, p["tax"])]
    side = np.sqrt(p["area"].clip(lower=50, upper=CAP))  # each unit as a square of its land area, 50 m² to 16 ha
    x, y = xy.x.values, xy.y.values
    geom = shapely.box(x - side / 2, y - side / 2, x + side / 2, y + side / 2)
    # a larger unit (farms, woods) keeps a 16 ha square and takes the rest of its land from the free hectares nearest its point
    geom, fill = fill_land(geom, x, y, p["area"].to_numpy(dtype=float), land(code), cap=CAP)
    out = gpd.GeoDataFrame(p[["tax", "value", "land", "units", "storeys", "group", "floor"]].reset_index(drop=True), geometry=geom, crs=CRS)
    out["homes"] = out["units"]  # the roll's dwelling units (logements)
    out["desc"] = p["rl0105a"].map(cubf_text).values  # the land-use code (CUBF) in words, for classify()
    out["taxed"] = out["tax"] > 0
    out["served"] = out["taxed"] & (pd.to_numeric(p["rl0403a"], errors="coerce").fillna(0).values > 0) & ~out["group"].isin(["vacant", "farm"])
    info = {"units": int(len(u)), "placed": int(len(out)), "fill": fill, "taxable_value": float(u["taxable"].sum()),
            "categories": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in cats.items()}}
    return out, info


def streets(slug: str, bounds) -> gpd.GeoSeries:
    f = DIR / f"osm_roads_{slug}.geojson"
    if not f.exists():
        name = CITIES[slug][1]
        # the streets in the city's box, in tiles of about 5 km (public Overpass servers drop heavy queries), each way
        # once by its id, then trimmed to the city's own limits (qc_bounds) so neighbouring cities' streets stay out
        mirrors = ["https://overpass.private.coffee/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
                   "https://overpass-api.de/api/interpreter"]
        west, south, east, north = bounds[0], bounds[1], bounds[2], bounds[3]
        ny, nx = max(1, math.ceil((north - south) / 0.045)), max(1, math.ceil((east - west) / 0.065))
        seen, feats = set(), []
        for i in range(ny):
            for j in range(nx):
                box = (south + (north - south) * i / ny, west + (east - west) * j / nx, south + (north - south) * (i + 1) / ny, west + (east - west) * (j + 1) / nx)
                q = (f'[out:json][timeout:120];way["highway"~"^(primary|secondary|tertiary|unclassified|residential|living_street|service)$"]'
                     f'({box[0]:.5f},{box[1]:.5f},{box[2]:.5f},{box[3]:.5f});out geom;')
                time.sleep(2)  # a gentle pace: the public servers refuse bursts
                for attempt in range(15):
                    try:
                        r = requests.post(mirrors[attempt % len(mirrors)], data={"data": q}, timeout=180, headers={"User-Agent": "tax-cost research (logan-daniels.com)"})
                        r.raise_for_status()
                        els = r.json()["elements"]
                        break
                    except (requests.RequestException, ValueError):
                        time.sleep(min(60, 5 * (attempt + 1)))
                else:
                    raise RuntimeError(f"{name}: no Overpass server answered for tile {i},{j}")
                for el in els:
                    if el.get("type") == "way" and el["id"] not in seen and len(el.get("geometry", [])) > 1:
                        seen.add(el["id"])
                        feats.append({"type": "Feature", "properties": {"highway": el["tags"].get("highway")},
                                      "geometry": {"type": "LineString", "coordinates": [[pt["lon"], pt["lat"]] for pt in el["geometry"]]}})
        print(f"  {name}: {len(feats):,} street ways from {ny * nx} tiles", flush=True)
        from .qc_bounds import boundary  # here, not at the top: qc_bounds imports this module
        g = gpd.GeoDataFrame.from_features(feats, crs=4326)
        g = gpd.clip(g, boundary(slug).to_crs(4326).iloc[0].buffer(0))
        f.write_text(g.to_json())
        print(f"  {name}: {len(g):,} street pieces within its limits", flush=True)
    return gpd.read_file(f).to_crs(CRS).geometry


def build(slug: str) -> None:
    code, name, centre = CITIES[slug]
    from .quebec_regions import ensure_roll  # here, not at the top: it imports this module
    ensure_roll([code])  # a city new to the study isn't in the roll extract yet
    cats, fn = finance(code)
    p, roll = lots(code, cats)
    from .qc_bounds import boundary  # the city's own limits: a few roll points sit far outside them (two Gatineau units near Trois-Rivières and south of Montréal)
    inside = p.geometry.centroid.within(boundary(slug).to_crs(CRS).iloc[0].buffer(100))
    roll["outside_limits"] = int((~inside).sum())
    p = p[inside].reset_index(drop=True)
    # 2025 spending by function: transport (roads, snow, public transit) and environmental health (water, sewers,
    # waste) along the streets; recreation and culture and financing charges over all lots; the rest over taxed lots
    total = sum(fn.values())
    spend = {"streets": (fn["transport"] + fn["hygiene"]), "every_lot": (fn["leisure"] + fn["financing"])}
    spend["taxed_lot"] = total - spend["streets"] - spend["every_lot"]
    bounds = p.to_crs(4326).total_bounds  # the lots' bounds, empty shapes skipped (a union of them can come out empty: NaN bounds)
    cost, info = spread(p, streets(slug, bounds), spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p.loc[p["cls"].eq("multi") & (p["storeys"] >= TOWER_STOREYS), "cls"] = "tower"  # the map's mid- and high-rise apartments
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other; density by homes per hectare
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": slug, "name": name, "country": "Canada", "centre": centre, "year": 2026, "currency": "CAD", "heights": True}
    write_grid(g, CRS, WEB / slug / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "functions_2025": fn, "cost_to_tax": k, "left_out": 0.0,
               "left_out_note": "nothing: water and the other services are in the municipal budget, and the school tax is provincial",
               "roll": roll, "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups, "points": True}
    write_json(WEB / slug / "summary.json", summary, pretty=True)
    print(f"{name}: {roll['units']:,} units; general property tax ${p['tax'].sum() / 1e6:,.0f}M "
          f"({', '.join(f'{c} {v['rate'] * 100:.4f}% ${v['revenue'] / 1e6:,.0f}M' for c, v in cats.items() if v['revenue'])}); "
          f"2025 spending ${total / 1e6:,.0f}M (streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; "
          f"{len(g):,} squares, {summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    for s in sys.argv[1:] or list(CITIES):
        build(s)
