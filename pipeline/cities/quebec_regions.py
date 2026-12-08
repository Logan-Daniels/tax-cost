"""Quebec's two metropolitan communities on one map each: Greater Montréal (the Communauté métropolitaine de
Montréal's municipalities) and Greater Québec (the Communauté métropolitaine de Québec's). The City of Montréal comes
from its own 2026 tax files on its assessment outlines (montreal.py); every other municipality from the MAMH roll,
2026 rates and 2025 spending (quebec.py). Each municipality keeps its own tax and its own spending, spread over its own
lots and streets and scaled to its own tax, so each still adds up to zero; the squares share one grid, each marked
with the municipality covering most of its lot area.

On the island of Montréal and in the Longueuil and Québec agglomerations, police, fire, water, public transit and the
like are the agglomeration's, paid for by each municipality's share (quote-part); the MAMH reports put those shares in
the functions they pay for, so they count here like a municipality's own spending.

Streets come from OpenStreetMap (Overpass) by each municipality's box, clipped to the land of its own lots, so no
names need matching between the MAMH and OpenStreetMap.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.quebec_regions greater-montreal greater-quebec
"""
from __future__ import annotations

import json
import sys
import time

import geopandas as gpd
import pandas as pd
import pyogrio
import requests
import shapely

from ..common import classify, RAW, TOWER_STOREYS, WEB, grid, groups_table, spread, write_grid, write_json
from . import montreal as M
from . import quebec as Q

DIR = RAW / "greater-montreal"
GPKG = Q.DIR / "Role2026_geopackage" / "Role_2026_2.gpkg"
REGIONS = {
    "greater-montreal": {"name": "Greater Montréal", "cm": "Communauté métropolitaine de Montréal", "crs": 32188, "centre": [45.53, -73.62],
                         "city": "66023"},
    "greater-quebec": {"name": "Greater Québec", "cm": "Communauté métropolitaine de Québec", "crs": 32187, "centre": [46.83, -71.25], "city": "23027"},
}
SKIP = {"66092"}  # L'Île-Dorval: an island of 74 summer cottages
ROADS = "primary|secondary|tertiary|unclassified|residential|living_street|service"


def members(region: str) -> list[tuple[str, str]]:
    dp = pd.read_csv(Q.DP, encoding="utf-8-sig", low_memory=False, dtype=str)
    m = dp[dp["nom_cm"] == REGIONS[region]["cm"]]
    out = [(str(c).zfill(5), n) for c, n in zip(m["cod_geo"], m["nom_organisme"]) if str(c).zfill(5) not in SKIP]
    city = REGIONS[region]["city"]  # the central city first
    return sorted(out, key=lambda cn: (cn[0] != city, cn[1]))


def ensure_roll(codes: list[str]) -> None:
    """Add any municipality missing from the roll extract (points, units, tax splits) from the provincial GeoPackage."""
    units = pd.read_parquet(Q.DIR / "qc_units.parquet")
    new = [c for c in codes if c not in set(units["code_mun"])]
    if not new:
        return
    where = "code_mun IN (" + ",".join(f"'{c}'" for c in new) + ")"
    u = pyogrio.read_dataframe(GPKG, layer="b05v_unite_evaln_2026", where=where, read_geometry=False)[list(units.columns)]
    r_old = pd.read_parquet(Q.DIR / "qc_repar.parquet")
    r = pyogrio.read_dataframe(GPKG, layer="b05v_repar_fisc_2026", where=where, read_geometry=False)
    r = r[[c for c in r_old.columns if c in r.columns]]
    pts_old = gpd.read_parquet(Q.DIR / "qc_points.parquet")
    pts = pyogrio.read_dataframe(GPKG, layer="rol_unite_p_2026", where=where, columns=["identifiant", "id_provinc", "code_mun"])
    key = lambda s: s.astype(str).str.replace(r"\.0$", "", regex=True).str.strip()  # noqa: E731  the points meet the units on id_provinc
    pts = pts.assign(k=key(pts["id_provinc"])).merge(u.assign(k=key(u["id_provinc"]))[["k", "mat18"]].drop_duplicates("k"), on="k")
    pts = pts.to_crs(pts_old.crs)[["identifiant", "code_mun", "mat18", "geometry"]]
    pts["identifiant"] = pts["identifiant"].astype(pts_old["identifiant"].dtype, errors="ignore")
    pd.concat([units, u.astype(units.dtypes.to_dict(), errors="ignore")], ignore_index=True).to_parquet(Q.DIR / "qc_units.parquet")
    pd.concat([r_old, r.astype(r_old.dtypes.to_dict(), errors="ignore")], ignore_index=True).to_parquet(Q.DIR / "qc_repar.parquet")
    gpd.GeoDataFrame(pd.concat([pts_old, pts], ignore_index=True), geometry="geometry", crs=pts_old.crs).to_parquet(Q.DIR / "qc_points.parquet")
    print(f"roll extract: {len(new)} municipalities added, {len(u):,} units")


def streets(code: str, lots: gpd.GeoDataFrame, crs) -> gpd.GeoSeries:
    """OpenStreetMap's local streets in the municipality's box, clipped to its own lots' land (buffered 60 m)."""
    f = DIR / f"osm_box_{code}.geojson"
    if not f.exists():
        DIR.mkdir(parents=True, exist_ok=True)
        w, s_, e, n = gpd.GeoSeries([lots.geometry.union_all().envelope], crs=crs).to_crs(4326).total_bounds
        q = f'[out:json][timeout:300];way["highway"~"^({ROADS})$"]({s_:.4f},{w:.4f},{n:.4f},{e:.4f});out geom;'
        for attempt, url in enumerate(["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
                                       "https://overpass.private.coffee/api/interpreter", "https://overpass-api.de/api/interpreter",
                                       "https://overpass.kumi.systems/api/interpreter"]):
            try:
                r = requests.post(url, data={"data": q}, timeout=600, headers={"User-Agent": "tax-cost research (logan-daniels.com)"})
                r.raise_for_status()
                elements = r.json()["elements"]
                break
            except (requests.RequestException, ValueError):
                if attempt == 4:
                    raise
                time.sleep(20 * (attempt + 1))
        feats = [{"type": "Feature", "properties": {"highway": el["tags"].get("highway")},
                  "geometry": {"type": "LineString", "coordinates": [[pt["lon"], pt["lat"]] for pt in el["geometry"]]}}
                 for el in elements if el.get("type") == "way" and len(el.get("geometry", [])) > 1]
        f.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
        time.sleep(3)
    s = gpd.read_file(f)
    if s.empty:
        return gpd.GeoSeries([], crs=crs)
    mask = shapely.simplify(lots.geometry.buffer(60).union_all(), 20)
    return gpd.clip(s.to_crs(crs), mask).geometry


def member(code: str, name: str, crs) -> tuple[gpd.GeoDataFrame, dict]:
    if code == "66023":
        p, roll = M.lots()
        p = p.to_crs(crs)
        spend = {"streets": M.STREETS * 1e6, "every_lot": M.EVERY_LOT * 1e6, "taxed_lot": (M.TOTAL - M.STREETS - M.EVERY_LOT) * 1e6}
        s, labels, classes = M.streets().to_crs(crs), M.LABELS, M.CLASS
    else:
        cats, fn = Q.finance(code)
        if not any(c["rate"] > 0 for c in cats.values()):  # Oka and Saint-Sulpice: blank rates in the 2026 forecasts, which would draw as empty squares
            raise ValueError("no 2026 general property tax rates in MAMH's budget forecasts")
        p, roll = Q.lots(code, cats)
        p = p.to_crs(crs)
        # a few units carry a placeholder location far outside their municipality: keep those near the rest of it
        c = p.geometry.centroid
        d = ((c.x - c.x.median()) ** 2 + (c.y - c.y.median()) ** 2) ** 0.5
        far = d > d.median() * 8 + 3000
        roll["dropped_far"] = int(far.sum())
        p = p[~far].reset_index(drop=True)
        total = sum(fn.values())
        spend = {"streets": fn["transport"] + fn["hygiene"], "every_lot": fn["leisure"] + fn["financing"]}
        spend["taxed_lot"] = total - spend["streets"] - spend["every_lot"]
        s, labels, classes = streets(code, p, crs), Q.LABELS, Q.CLASS
    cost, info = spread(p, s, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(classes).fillna("other")
    p.loc[p["cls"].eq("multi") & (p["storeys"] >= TOWER_STOREYS), "cls"] = "tower"  # the map's mid- and high-rise apartments
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other; density by homes per hectare
    p["mun"] = code
    groups = groups_table(p, labels)
    for r in groups:
        r["class"] = classes.get(r["key"], "other")
    box = gpd.GeoSeries([p.geometry.union_all().envelope], crs=crs).to_crs(4326).total_bounds
    out = {"code": code, "name": name, "tax_total": float(p["tax"].sum()), "lot_ha": float(p.geometry.area.sum() / 1e4), "cost_to_tax": k,
           "budget": info, "groups": groups, "box": [round(float(v), 4) for v in box], "points": code != "66023",
           "dropped_far": roll.get("dropped_far", 0)}
    return p[["tax", "cost", "net", "value", "land", "cls", "group", "mun", "geometry"] + [c for c in ("homes", "floor", "sub", "f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth") if c in p]], out


def build(region: str) -> None:
    cfg, crs = REGIONS[region], REGIONS[region]["crs"]
    ms = members(region)
    ensure_roll([c for c, _ in ms if c != "66023"])
    parts, summaries = [], []
    for code, name in ms:
        try:
            p, s = member(code, name, crs)
        except Exception as e:  # a municipality the data can't place (no units, no budget) is left out and named
            print(f"  {name} ({code}) left out: {type(e).__name__}: {e}")
            continue
        parts.append(p)
        summaries.append(s)
        houses = next((r for r in s["groups"] if r["key"] == "houses"), None)
        print(f"  {name}: {len(p):,} lots, tax ${s['tax_total'] / 1e6:,.1f}M, spending ${s['budget']['total'] / 1e6:,.1f}M "
              f"({s['budget']['placed_pct']:.0f}% of street points placed); houses {(houses or {}).get('ratio') or 0:.2f}; dropped far {s['dropped_far']}")
    p = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=crs)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": region, "name": cfg["name"], "country": "Canada", "centre": cfg["centre"], "year": 2026, "currency": "CAD", "heights": True,
            "all_label": f"All {len(summaries)} municipalities", "members": [{"code": m["code"], "name": m["name"], "box": m["box"]} for m in summaries]}
    write_grid(g, crs, WEB / region / "grid.geojson", meta)
    labels, classes = {**Q.LABELS, **M.LABELS}, {**Q.CLASS, **M.CLASS}
    groups = groups_table(p, labels)
    for r in groups:
        r["class"] = classes.get(r["key"], "other")
    total = sum(m["budget"]["total"] for m in summaries)
    summary = {**{k: v for k, v in meta.items() if k != "members"}, "region": True, "members": summaries,
               "tax_total": float(p["tax"].sum()), "budget": {"total": float(total)}, "cost_to_tax": float(p["tax"].sum() / total), "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups, "left_out_members": sorted(set(n for _, n in ms) - set(m["name"] for m in summaries))}
    write_json(WEB / region / "summary.json", summary, pretty=True)
    print(f"{cfg['name']}: {len(summaries)} municipalities, {len(p):,} lots, tax ${summary['tax_total'] / 1e6:,.0f}M; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")


if __name__ == "__main__":
    for region in sys.argv[1:] or list(REGIONS):
        build(region)
