"""Greater Montréal on one map: the City of Montréal (its own 2026 tax files on its assessment outlines, as in
montreal.py), the island's other municipalities, Laval and the five of the Longueuil agglomeration (the MAMH roll,
2026 rates and 2025 spending, as in quebec.py). Each municipality keeps its own tax and its own spending, spread over
its own lots and streets and scaled to its own tax, so each still adds up to zero; the squares share one grid, each
marked with the municipality covering most of its lot area.

On the island, police, fire, water, public transit and the like are the agglomeration's, paid for by each
municipality's share (quote-part); the MAMH reports put those shares in the functions they pay for, so they count
here like the municipality's own spending.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.greater_montreal
"""
from __future__ import annotations

import json
import time

import geopandas as gpd
import pandas as pd
import requests

from ..common import RAW, TOWER_STOREYS, WEB, grid, groups_table, spread, write_grid, write_json
from . import montreal as M
from . import quebec as Q

SLUG, CRS = "greater-montreal", 32188  # NAD83 / MTM zone 8, as for the City of Montréal
DIR = RAW / SLUG
# the City of Montréal first, then the island's other municipalities, Laval, and the Longueuil agglomeration
# (L'Île-Dorval, an island of 74 summer cottages with no streets, is left out)
MEMBERS = [("66023", "Montréal"), ("66032", "Westmount"), ("66072", "Mont-Royal"), ("66058", "Côte-Saint-Luc"), ("66062", "Hampstead"),
           ("66047", "Montréal-Ouest"), ("66007", "Montréal-Est"), ("66087", "Dorval"), ("66097", "Pointe-Claire"),
           ("66142", "Dollard-Des Ormeaux"), ("66102", "Kirkland"), ("66107", "Beaconsfield"), ("66112", "Baie-D'Urfé"),
           ("66117", "Sainte-Anne-de-Bellevue"), ("66127", "Senneville"), ("65005", "Laval"), ("58227", "Longueuil"), ("58007", "Brossard"),
           ("58033", "Boucherville"), ("58037", "Saint-Bruno-de-Montarville"), ("58012", "Saint-Lambert")]
OSM_NAMES = {"Dollard-Des Ormeaux": "Dollard-des-Ormeaux"}
CACHED = {"65005": Q.DIR / "osm_roads_laval.geojson", "58227": Q.DIR / "osm_roads_longueuil.geojson"}


def streets(code: str, name: str, bounds) -> gpd.GeoSeries:
    f = CACHED.get(code, DIR / f"osm_roads_{code}.geojson")
    if not f.exists():
        DIR.mkdir(parents=True, exist_ok=True)
        osm = OSM_NAMES.get(name, name)  # OpenStreetMap's spelling where it differs from the MAMH's
        q = (f'[out:json][timeout:300];area["name"="{osm}"]["boundary"="administrative"]["admin_level"="8"]->.a;'
             f'way(area.a)["highway"~"^(primary|secondary|tertiary|unclassified|residential|living_street|service)$"]'
             f'({bounds[1]:.4f},{bounds[0]:.4f},{bounds[3]:.4f},{bounds[2]:.4f});out geom;')  # the box keeps out namesakes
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
        if not feats:
            raise SystemExit(f"no streets for {name} in OpenStreetMap: add its spelling to OSM_NAMES")
        f.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
        time.sleep(2)
    return gpd.read_file(f).to_crs(CRS).geometry


def member(code: str, name: str) -> tuple[gpd.GeoDataFrame, dict]:
    if code == "66023":
        p, roll = M.lots()
        spend = {"streets": M.STREETS * 1e6, "every_lot": M.EVERY_LOT * 1e6, "taxed_lot": (M.TOTAL - M.STREETS - M.EVERY_LOT) * 1e6}
        s, labels, classes = M.streets(), M.LABELS, M.CLASS
    else:
        cats, fn = Q.finance(code)
        p, roll = Q.lots(code, cats)
        p = p.to_crs(CRS)
        # a few units carry a placeholder location far outside their municipality: keep those near the rest of it
        c = p.geometry.centroid
        d = ((c.x - c.x.median()) ** 2 + (c.y - c.y.median()) ** 2) ** 0.5
        far = d > d.median() * 8 + 3000
        roll["dropped_far"] = int(far.sum())
        p = p[~far].reset_index(drop=True)
        total = sum(fn.values())
        spend = {"streets": fn["transport"] + fn["hygiene"], "every_lot": fn["leisure"] + fn["financing"]}
        spend["taxed_lot"] = total - spend["streets"] - spend["every_lot"]
        bounds = gpd.GeoSeries([p.geometry.union_all().envelope], crs=CRS).to_crs(4326).total_bounds
        s, labels, classes = streets(code, name, bounds), Q.LABELS, Q.CLASS
    cost, info = spread(p, s, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(classes).fillna("other")
    p.loc[p["cls"].eq("multi") & (p["storeys"] >= TOWER_STOREYS), "cls"] = "tower"  # the map's mid- and high-rise apartments
    p["mun"] = code
    groups = groups_table(p, labels)
    for r in groups:
        r["class"] = classes.get(r["key"], "other")
    box = gpd.GeoSeries([p.geometry.union_all().envelope], crs=CRS).to_crs(4326).total_bounds
    out = {"code": code, "name": name, "tax_total": float(p["tax"].sum()), "lot_ha": float(p.geometry.area.sum() / 1e4), "cost_to_tax": k,
           "budget": info, "groups": groups, "box": [round(float(v), 4) for v in box], "points": code != "66023", "dropped_far": roll.get("dropped_far", 0)}
    return p[["tax", "cost", "net", "value", "land", "cls", "group", "mun", "geometry"]], out


def build() -> None:
    parts, members = [], []
    for code, name in MEMBERS:
        p, s = member(code, name)
        parts.append(p)
        members.append(s)
        g = s["groups"]
        houses = next((r for r in g if r["key"] == "houses"), None)
        print(f"  {name}: {len(p):,} lots, tax ${s['tax_total'] / 1e6:,.1f}M, spending ${s['budget']['total'] / 1e6:,.1f}M "
              f"({s['budget']['placed_pct']:.0f}% of street points placed); houses {houses['ratio'] if houses else 0:.2f}; dropped far {s.get('dropped_far', 0)}")
    p = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=CRS)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Greater Montréal", "country": "Canada", "centre": [45.53, -73.62], "year": 2026, "currency": "CAD", "heights": True,
            "members": [{"code": m["code"], "name": m["name"], "box": m["box"]} for m in members]}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, {**Q.LABELS, **M.LABELS})
    for r in groups:
        r["class"] = {**Q.CLASS, **M.CLASS}.get(r["key"], "other")
    summary = {**{k: v for k, v in meta.items() if k != "members"}, "region": True, "members": members,
               "tax_total": float(p["tax"].sum()), "budget": {"total": float(sum(m["budget"]["total"] for m in members))},
               "cost_to_tax": float(p["tax"].sum() / sum(m["budget"]["total"] for m in members)), "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Greater Montréal: {len(members)} municipalities, {len(p):,} lots, tax ${summary['tax_total'] / 1e6:,.0f}M; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")


if __name__ == "__main__":
    build()
