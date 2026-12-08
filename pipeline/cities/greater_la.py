"""Greater Los Angeles on one map: Los Angeles County's 88 cities, each with its own fiscal 2023-24 property tax and
spending from its annual report to the State Controller (summarised by la_sco.py), spread over its own lots and
streets and scaled to its own tax, so each still adds up to zero.

Lots: the County Assessor's parcels and roll values (the City of Los Angeles's from la.py, the others' from
la_region_fetch.py), a parcel belonging to the city whose share of the 1% levy it pays (TaxRateCity); Proposition 13
puts every parcel on the same rate, so each city's tax follows net assessed value. Condominium units, drawn as stacked
copies of their lot, are summed onto it. Streets: the Census Bureau's TIGER/Line 2025 roads for the county, clipped to
each city's lots. Unincorporated land, the County's own, is left out.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.la_region_fetch   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.la_sco            # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.greater_la
"""
from __future__ import annotations

import json

import geopandas as gpd
import pandas as pd
import requests
import shapely

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json
from . import la as L

SLUG, CRS = "greater-la", L.METRIC
DIR = RAW / "la"
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_06037_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}


def city_lots(city: str) -> gpd.GeoDataFrame:
    p = gpd.read_parquet(DIR / "region" / f"{city.upper().replace(' ', '_')}.parquet").to_crs(CRS)
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    p["value"] = num("Roll_LandValue") + num("Roll_ImpValue") + num("Roll_FixtureValue") + num("Roll_PersPropValue")
    exempt = num("Roll_HomeOwnersExemp") + num("Roll_RealEstateExemp") + num("Roll_PersPropExemp") + num("Roll_FixtureExemp")
    p["net"] = (p["value"] - exempt).clip(lower=0)
    p["land"] = num("Roll_LandValue")
    p["built"] = num("Roll_ImpValue") > 0
    p["group"] = p["UseCode"].map(L.group)
    p["homes"], p["floor"] = L.density(p)
    p["key"] = p.geometry.normalize().to_wkb(hex=True)
    n = p.groupby("key")["AIN"].transform("size")
    p.loc[(n > 1) & p["group"].isin(["houses", "condos", "apartments"]), "group"] = "condos"
    agg = p.groupby("key").agg(value=("value", "sum"), net=("net", "sum"), land=("land", "sum"), built=("built", "any"),
                               homes=("homes", "sum"), floor=("floor", "sum"), group=("group", lambda g: g.mode().iat[0]))
    out = gpd.GeoDataFrame(agg, geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS).reset_index(drop=True)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    return out[out.geometry.area > 0].reset_index(drop=True)


def roads() -> gpd.GeoDataFrame:
    f = DIR / "tl_roads_06037.zip"
    if not f.exists():
        r = requests.get(TIGER, timeout=900)
        r.raise_for_status()
        f.write_bytes(r.content)
    r = gpd.read_file(f"zip://{f}")
    return r[r["MTFCC"].isin(KEEP)].to_crs(CRS)


def clip(rd: gpd.GeoDataFrame, p: gpd.GeoDataFrame) -> gpd.GeoSeries:
    mask = shapely.simplify(p.geometry.buffer(60).union_all(), 20)
    x0, y0, x1, y1 = p.total_bounds
    return gpd.clip(rd.cx[x0 - 100:x1 + 100, y0 - 100:y1 + 100], mask).geometry


def build() -> None:
    sco = json.loads((DIR / "sco_summary_2024.json").read_text())
    rd = roads()
    parts, members = [], []
    for i, (name, c) in enumerate(sorted(sco.items(), key=lambda kv: (kv[0] != "Los Angeles", kv[0]))):
        if name == "Los Angeles":
            p, _ = L.lots()
            p = p.to_crs(CRS).copy()
        else:
            p = city_lots(name)
        if p.empty or c["property_tax"] <= 0 or p["net"].sum() <= 0:
            print(f"  {name}: left out ({len(p)} lots, property tax {c['property_tax']:,.0f})")
            continue
        p["tax"] = p["net"] * c["property_tax"] / p["net"].sum()
        p.loc[p["tax"] <= 0, "group"] = "exempt"
        p["taxed"] = p["tax"] > 0
        p["served"] = p["taxed"] & p["built"].astype(bool) & (p["group"] != "vacant")
        spend = {w: max(c[w], 0.0) for w in ("streets", "every_lot", "taxed_lot")}
        cost, info = spread(p, clip(rd, p), spend)
        k = p["tax"].sum() / cost.sum()
        p["cost"] = cost * k
        p["net_balance"] = p["tax"] - p["cost"]
        p = p.rename(columns={"net": "net_value"}).rename(columns={"net_balance": "net"})
        p["cls"] = p["group"].map(L.CLASS).fillna("other")
        p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
        code = f"{i:03d}"
        p["mun"] = code
        groups = groups_table(p, L.LABELS)
        for x in groups:
            x["class"] = L.CLASS.get(x["key"], "other")
        box = gpd.GeoSeries([p.geometry.union_all().envelope], crs=CRS).to_crs(4326).total_bounds
        members.append({"code": code, "name": name, "tax_total": float(p["tax"].sum()), "lot_ha": float(p.geometry.area.sum() / 1e4), "cost_to_tax": k,
                        "budget": {**info, **spend}, "groups": groups, "box": [round(float(v), 4) for v in box]})
        parts.append(p[[c for c in ["tax", "cost", "net", "value", "land", "cls", "group", "mun", "geometry", "homes", "floor", "sub", "f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"] if c in p]])
        houses = next((x for x in groups if x["key"] == "houses"), {})
        print(f"  {name}: {len(p):,} lots, tax ${p['tax'].sum() / 1e6:,.1f}M, spending ${info['total'] / 1e6:,.1f}M "
              f"({info['placed_pct']:.0f}% of street points placed); houses {houses.get('ratio') or 0:.2f}", flush=True)
    p = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=CRS)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Greater Los Angeles", "country": "United States", "centre": [34.05, -118.25], "year": 2024, "currency": "USD", "heights": False,
            "all_label": f"All {len(members)} cities", "member_noun": "City", "members": [{"code": x["code"], "name": x["name"], "box": x["box"]} for x in members]}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, L.LABELS)
    for x in groups:
        x["class"] = L.CLASS.get(x["key"], "other")
    total = sum(x["budget"]["total"] for x in members)
    summary = {**{k: v for k, v in meta.items() if k != "members"}, "region": True, "members": members, "tax_total": float(p["tax"].sum()),
               "budget": {"total": float(total)}, "cost_to_tax": float(p["tax"].sum() / total), "left_out": 0.0, "lot_ha": float(p.geometry.area.sum() / 1e4),
               "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()), "cells_deficit": int((g.net < 0).sum()),
               "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Greater Los Angeles: {len(members)} cities, {len(p):,} lots, tax ${summary['tax_total'] / 1e6:,.0f}M; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")


if __name__ == "__main__":
    build()
