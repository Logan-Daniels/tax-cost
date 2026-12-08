"""Greater Chicago on one map: Cook County's cities, villages and towns, each with its own fiscal 2024 property tax
and spending from its annual financial report to the Illinois Comptroller (summarised by cook_afr.py), spread over its
own lots and streets and scaled to its own tax, so each still adds up to zero; the squares share one grid, each marked
with the municipality covering most of its lot area.

Lots: the Assessor's parcel universe (a PIN belongs to the municipality that taxes it, tax_municipality_name), its 2025
board-of-review values and exempt list, on the County's parcel outlines by PIN10, as chicago.py does for the City;
each municipality's tax follows assessed value (Cook assesses homes at 10% and business at 25% of market value, so the
assessed value already carries the classification). Chicago itself comes from chicago.py's lots. Streets: the Census
Bureau's TIGER/Line 2025 roads for Cook County, secondary roads, local streets and alleys (interstates, ramps, private
roads, walkways and paths left out), clipped to each municipality's lots.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.cook_fetch   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.cook_afr     # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.greater_chicago
"""
from __future__ import annotations

import glob
import json
import re

import geopandas as gpd
import pandas as pd
import shapely

from ..common import classify, merge_stacked, RAW, WEB, grid, groups_table, spread, write_grid, write_json
from . import chicago as C

SLUG, CRS = "greater-chicago", 26916  # NAD83 / UTM zone 16N, as for Chicago
DIR = RAW / "cook"
KEEP = {"S1200", "S1400", "S1730"}  # secondary roads, local streets, alleys


ALIASES = {"ELKGROVE": "ELKGROVEVILLAGE"}  # the Comptroller's name against the Assessor's


def key(name: str) -> str:
    """A municipality's name as both sources can agree on it: no "Village of", no spaces or punctuation (Hazel Crest
    and HAZELCREST, Northlake and NORTH LAKE)."""
    n = re.sub(r"^(VILLAGE|CITY|TOWN|TOWNSHIP) OF ", "", str(name).upper().strip())
    n = re.sub(r"[^A-Z]", "", n)
    return ALIASES.get(n, n)


def suburbs() -> gpd.GeoDataFrame:
    """Suburban lots: PINs grouped onto their PIN10 outlines, each with the municipality taxing most of its value."""
    uni = pd.read_csv(DIR / "universe.csv", dtype=str)
    val = pd.read_csv(DIR / "values_2025.csv", dtype=str)
    exempt = set(pd.read_csv(C.DIR / "exempt_2025.csv", dtype=str)["pin"])
    u = uni.merge(val[["pin", "board_land", "board_bldg", "board_tot", "certified_tot"]], on="pin", how="left")
    u["av"] = pd.to_numeric(u["board_tot"], errors="coerce").fillna(pd.to_numeric(u["certified_tot"], errors="coerce")).fillna(0)
    u.loc[u["pin"].isin(exempt) | u["class"].astype(str).str.upper().eq("EX"), "av"] = 0
    u["land"] = pd.to_numeric(u["board_land"], errors="coerce").fillna(0)
    u["built"] = pd.to_numeric(u["board_bldg"], errors="coerce").fillna(0) > 0
    u["group"] = u["class"].map(C.group)
    u["desc"] = u["class"].map(C.cook_words)  # the class in words, as in chicago.py
    u["tall"] = u["class"].astype(str).str.replace("-", "").str.strip().eq("391")
    u["muni"] = u["tax_municipality_name"].map(key)
    by = u.groupby("pin10").agg(desc=("desc", "first"), av=("av", "sum"), land=("land", "sum"), built=("built", "any"), tall=("tall", "any"),
                                muni=("muni", lambda m: m.mode().iat[0]),
                                group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    from .cook_homes import homes_by_pin10
    by["homes"] = pd.Series(by.index.map(homes_by_pin10()), index=by.index).fillna(0.0)  # dwelling units (cook_homes.py)
    shapes = pd.concat([gpd.read_parquet(f) for f in sorted(glob.glob(str(DIR / "parcels_pin" / "area_*.parquet")))], ignore_index=True)
    shapes = gpd.GeoDataFrame(shapes, geometry="geometry", crs=4326).dissolve(by="Pin10").to_crs(CRS)
    p = shapes.join(by, how="inner").reset_index(drop=True)
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    agg = {c: "sum" if c in ("av", "land", "homes") else "any" if p[c].dtype == bool else "first" for c in p.columns if c != "geometry"}
    p, folded = merge_stacked(p, agg, order="av")  # air-rights and divided parcels on one outline, as in chicago.py; the rest from the most valuable
    print(f"  suburbs: stacked outlines merged: {folded:,} copies")
    print(f"suburban Cook: {len(u):,} PINs on {len(p):,} outlines; {by.loc[by.index.isin(shapes.index), 'av'].sum() / by['av'].sum() * 100:.1f}% of assessed value placed")
    return p


def roads() -> gpd.GeoDataFrame:
    r = gpd.read_file(f"zip://{DIR / 'tl_roads.zip'}")
    return r[r["MTFCC"].isin(KEEP)].to_crs(CRS)


def clip(rd: gpd.GeoDataFrame, p: gpd.GeoDataFrame) -> gpd.GeoSeries:
    mask = shapely.simplify(p.geometry.buffer(60).union_all(), 20)
    x0, y0, x1, y1 = p.total_bounds
    return gpd.clip(rd.cx[x0 - 100:x1 + 100, y0 - 100:y1 + 100], mask).geometry


def build() -> None:
    afr = json.loads((DIR / "afr_summary_2024.json").read_text())
    sub = suburbs()
    rd = roads()
    parts, members = [], []
    for code, m in sorted(afr.items(), key=lambda kv: (kv[1]["name"] != "Chicago", kv[1]["name"])):
        name = m["name"]
        if name == "Chicago":
            p, _ = C.lots()
            p = p.to_crs(CRS)
            p["muni"] = key("Chicago")
        else:
            p = sub[sub["muni"] == key(name)].reset_index(drop=True)
        if p.empty or m["property_tax"] <= 0 or p["av"].sum() <= 0:
            print(f"  {name}: left out ({len(p)} lots, property tax {m['property_tax']:,.0f})")
            continue
        p = p.copy()
        p["tax"] = p["av"] * m["property_tax"] / p["av"].sum()
        p["value"] = p["av"]
        p.loc[p["tax"] <= 0, "group"] = "exempt"
        p["taxed"] = p["tax"] > 0
        p["served"] = p["taxed"] & p["built"].astype(bool) & (p["group"] != "vacant")
        spend = {w: max(m[w], 0.0) for w in ("streets", "every_lot", "taxed_lot")}
        cost, info = spread(p, clip(rd, p), spend)
        k = p["tax"].sum() / cost.sum()
        p["cost"] = cost * k
        p["net"] = p["tax"] - p["cost"]
        p["cls"] = p["group"].map(C.CLASS).fillna("other")
        p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
        p.loc[p["cls"].eq("multi") & p["tall"].astype(bool), "cls"] = "tower"
        p["mun"] = code
        groups = groups_table(p, C.LABELS)
        for r in groups:
            r["class"] = C.CLASS.get(r["key"], "other")
        box = gpd.GeoSeries([p.geometry.union_all().envelope], crs=CRS).to_crs(4326).total_bounds
        members.append({"code": code, "name": name, "tax_total": float(p["tax"].sum()), "lot_ha": float(p.geometry.area.sum() / 1e4), "cost_to_tax": k,
                        "budget": {**info, "by_function": m["by_function"]}, "groups": groups, "box": [round(float(v), 4) for v in box]})
        parts.append(p[[c for c in ["tax", "cost", "net", "value", "land", "cls", "group", "mun", "geometry", "homes", "sub", "f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"] if c in p]])
        houses = next((r for r in groups if r["key"] == "houses"), {})
        print(f"  {name}: {len(p):,} lots, tax ${p['tax'].sum() / 1e6:,.1f}M, spending ${info['total'] / 1e6:,.1f}M "
              f"({info['placed_pct']:.0f}% of street points placed); houses {houses.get('ratio') or 0:.2f}")
    p = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=CRS)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Greater Chicago", "country": "United States", "centre": [41.84, -87.75], "year": 2024, "currency": "USD", "heights": True,
            "all_label": f"All {len(members)} municipalities", "members": [{"code": x["code"], "name": x["name"], "box": x["box"]} for x in members]}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, C.LABELS)
    for r in groups:
        r["class"] = C.CLASS.get(r["key"], "other")
    total = sum(x["budget"]["total"] for x in members)
    summary = {**{k: v for k, v in meta.items() if k != "members"}, "region": True, "members": members, "tax_total": float(p["tax"].sum()),
               "budget": {"total": float(total)}, "cost_to_tax": float(p["tax"].sum() / total), "left_out": 0.0, "lot_ha": float(p.geometry.area.sum() / 1e4),
               "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()), "cells_deficit": int((g.net < 0).sum()),
               "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Greater Chicago: {len(members)} municipalities, {len(p):,} lots, tax ${summary['tax_total'] / 1e6:,.0f}M; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")


if __name__ == "__main__":
    build()
