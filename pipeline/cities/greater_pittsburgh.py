"""Greater Pittsburgh on one map: Allegheny County's 128 municipalities (Pittsburgh and the three other cities, 82
boroughs and 42 townships), each with its own 2024 real estate tax and spending from its Annual Audit and Financial
Report to the Pennsylvania Department of Community and Economic Development (the Statewide Municipal AFR report),
spread over its own lots and streets and scaled to its own tax, so each still adds up to zero.

Lots: Allegheny County's assessments and parcel outlines (WPRDC, as in pittsburgh.py), each municipality's tax by
local assessed value (Pennsylvania requires one rate for all real property within a municipality). Spending by
function: highways and streets, solid waste and other public works along the streets; culture and recreation and debt
service over all lots; general government, police, fire, code enforcement, other public safety, health and human
services, libraries, community development and other over taxed lots with buildings. The sewer, water, electric and gas
systems (paid for by their own charges) and other financing uses are left out. Streets: the Census Bureau's TIGER/Line
2025 roads for Allegheny County (secondary roads, local streets and alleys), clipped to each municipality's lots.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.greater_pittsburgh
"""
from __future__ import annotations

import re

import geopandas as gpd
import pandas as pd
import pyogrio
import requests
import shapely

from ..common import classify, census_blocks, census_homes, RAW, TOWER_STOREYS, WEB, grid, groups_table, spread, write_grid, write_json
from . import pittsburgh as P

SLUG, CRS = "greater-pittsburgh", P.CRS
DIR = RAW / "allegheny"
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_42003_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
STREETS = ["Public Works-Highways and Streets Expenditures", "Solid Waste Expenditures", "Other Public Works Expenditures"]
EVERY = ["Culture and Recreation Expenditures", "Debt Service Expenditures"]
TAXED = ["General Government Expenditures", "Police Expenditures", "Fire Expenditures", "UCC and Code Enforcement Expenditures",
         "Other Public Safety Expenditures", "Health and Human Services Expenditures", "Libraries Expenditures",
         "Community Development Expenditures", "Other Expenditures"]
CITY_WARDS = {"PITTSBURGH": (101, 199), "CLAIRTON": (201, 299), "DUQUESNE": (301, 399), "MCKEESPORT": (401, 499)}



_blocks = None


def BLOCKS():
    global _blocks
    if _blocks is None:
        _blocks = census_blocks("42", ('003',), CRS)
    return _blocks

def key(name: str) -> str:
    n = str(name).upper().replace("MOUNT ", "MT ").replace("MT.", "MT ")
    n = re.sub(r"\b(BORO|BOROUGH|TWP|TOWNSHIP|CITY)\b", "", n)
    return re.sub(r"[^A-Z]", "", n)


def municipality(code: int, desc: str) -> tuple[str, str]:
    """The assessments' municipality code as (kind, name key): wards are their city's."""
    for city, (lo, hi) in CITY_WARDS.items():
        if lo <= code <= hi:
            return "City", city
    return ("Borough" if code < 900 else "Township"), key(desc)


def afr() -> pd.DataFrame:
    x = pd.read_excel(DIR / "statewide_muni_afr_2024.xls", engine="xlrd")
    x = x[x["County Name"].astype(str).str.upper() == "ALLEGHENY"].copy()
    x["kind"] = x["Municipality Type"].map(lambda t: "City" if "City" in str(t) else "Township" if "Township" in str(t) else "Borough")
    x["k"] = x["Municipality Name"].map(key)
    for c in STREETS + EVERY + TAXED + ["Real Estate Tax Revenues"]:
        x[c] = pd.to_numeric(x[c], errors="coerce").fillna(0)
    return x


def lots_all() -> gpd.GeoDataFrame:
    a = pd.read_csv(P.DIR / "assessments.csv", dtype=str, usecols=["PARID", "MUNICODE", "MUNIDESC", "TAXCODE", "CLASSDESC", "USEDESC", "LOCALLAND",
                                                                    "LOCALBUILDING", "LOCALTOTAL", "FAIRMARKETTOTAL", "FAIRMARKETLAND", "STORIES"])
    num = lambda c: pd.to_numeric(a[c], errors="coerce").fillna(0)  # noqa: E731
    a["av"] = num("LOCALTOTAL").where(a["TAXCODE"] == "T", 0.0)
    a["value"], a["land"], a["built"], a["storeys"] = num("FAIRMARKETTOTAL"), num("FAIRMARKETLAND"), num("LOCALBUILDING") > 0, num("STORIES")
    a["group"] = [P.group(c, u) for c, u in zip(a["CLASSDESC"], a["USEDESC"])]
    km = {c: municipality(int(c), d) for c, d in a[["MUNICODE", "MUNIDESC"]].drop_duplicates().itertuples(index=False) if str(c).isdigit()}
    a["kind"] = a["MUNICODE"].map(lambda c: km.get(c, ("", ""))[0])
    a["k"] = a["MUNICODE"].map(lambda c: km.get(c, ("", ""))[1])
    g = pyogrio.read_dataframe(P.DIR / "parcels_county.geojson", columns=["PIN"]).to_crs(CRS)
    p = g.merge(a, left_on="PIN", right_on="PARID", how="inner")
    p["key"] = p.geometry.normalize().to_wkb(hex=True)
    n = p.groupby("key")["PIN"].transform("size")
    p.loc[(n > 1) & p["group"].eq("houses"), "group"] = "condos"
    agg = p.groupby("key").agg(av=("av", "sum"), value=("value", "sum"), land=("land", "max"), built=("built", "any"), storeys=("storeys", "max"),
                               kind=("kind", "first"), k=("k", "first"),
                               group=("group", lambda s: "condos" if (s == "condos").any() else s.mode().iat[0]))
    out = gpd.GeoDataFrame(agg, geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS).reset_index(drop=True)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    out = out[out.geometry.area > 0].reset_index(drop=True)
    print(f"Allegheny County: {len(a):,} parcels on {len(out):,} lots")
    return out


def roads() -> gpd.GeoDataFrame:
    f = DIR / "tl_roads.zip"
    if not f.exists():
        r = requests.get(TIGER, timeout=600)
        r.raise_for_status()
        f.write_bytes(r.content)
    r = gpd.read_file(f"zip://{f}")
    return r[r["MTFCC"].isin(KEEP)].to_crs(CRS)


def clip(rd: gpd.GeoDataFrame, p: gpd.GeoDataFrame) -> gpd.GeoSeries:
    mask = shapely.simplify(p.geometry.buffer(60).union_all(), 20)
    x0, y0, x1, y1 = p.total_bounds
    return gpd.clip(rd.cx[x0 - 100:x1 + 100, y0 - 100:y1 + 100], mask).geometry


def build() -> None:
    fin = afr()
    lots = lots_all()
    rd = roads()
    parts, members = [], []
    for _, m in fin.assign(order=fin["kind"] != "City").sort_values(["order", "Municipality Name"]).iterrows():  # the cities first
        name = m["Municipality Name"].title().replace(" Twp", " Township").replace(" Boro", "").replace(" City", "")
        name = re.sub(r"\bMc(\w)", lambda x: "Mc" + x.group(1).upper(), name).replace("Mt ", "Mt. ").replace("St ", "St. ")
        p = lots[(lots["kind"] == m["kind"]) & (lots["k"] == m["k"])].reset_index(drop=True).copy()
        tax_total = m["Real Estate Tax Revenues"]
        if p.empty or tax_total <= 0 or p["av"].sum() <= 0:
            print(f"  {name}: left out ({len(p)} lots, real estate tax {tax_total:,.0f})")
            continue
        p["tax"] = p["av"] * tax_total / p["av"].sum()
        p.loc[p["tax"] <= 0, "group"] = "exempt"
        p["taxed"] = p["tax"] > 0
        p["served"] = p["taxed"] & p["built"] & (p["group"] != "vacant")
        spend = {"streets": float(m[STREETS].sum()), "every_lot": float(m[EVERY].sum()), "taxed_lot": float(m[TAXED].sum())}
        p["homes"] = census_homes(p, BLOCKS())  # 2020 census housing units by block (common.census_homes)
        cost, info = spread(p, clip(rd, p), spend)
        k = p["tax"].sum() / cost.sum()
        p["cost"] = cost * k
        p["net"] = p["tax"] - p["cost"]
        p["cls"] = p["group"].map(P.CLASS).fillna("other")
        p = classify(p, other_group="other", homes_by_lot=False)  # subgroups; transport and utilities to other
        p.loc[p["cls"].eq("multi") & (p["storeys"] >= TOWER_STOREYS), "cls"] = "tower"
        code = str(m["Municipality ID"])
        p["mun"] = code
        groups = groups_table(p, P.LABELS)
        for r in groups:
            r["class"] = P.CLASS.get(r["key"], "other")
        box = gpd.GeoSeries([p.geometry.union_all().envelope], crs=CRS).to_crs(4326).total_bounds
        members.append({"code": code, "name": name, "tax_total": float(p["tax"].sum()), "lot_ha": float(p.geometry.area.sum() / 1e4), "cost_to_tax": k,
                        "budget": {**info, **spend}, "groups": groups, "box": [round(float(v), 4) for v in box]})
        parts.append(p[[c for c in ["tax", "cost", "net", "value", "land", "cls", "group", "mun", "geometry", "homes", "sub", "f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"] if c in p]])
        houses = next((r for r in groups if r["key"] == "houses"), {})
        print(f"  {name}: {len(p):,} lots, tax ${p['tax'].sum() / 1e6:,.1f}M, spending ${info['total'] / 1e6:,.1f}M "
              f"({info['placed_pct']:.0f}% of street points placed); houses {houses.get('ratio') or 0:.2f}")
    p = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=CRS)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Greater Pittsburgh", "country": "United States", "centre": [40.44, -79.98], "year": 2024, "currency": "USD", "heights": True,
            "all_label": f"All {len(members)} municipalities", "members": [{"code": x["code"], "name": x["name"], "box": x["box"]} for x in members]}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, P.LABELS)
    for r in groups:
        r["class"] = P.CLASS.get(r["key"], "other")
    total = sum(x["budget"]["total"] for x in members)
    summary = {**{k: v for k, v in meta.items() if k != "members"}, "region": True, "members": members, "tax_total": float(p["tax"].sum()),
               "budget": {"total": float(total)}, "cost_to_tax": float(p["tax"].sum() / total), "left_out": 0.0, "lot_ha": float(p.geometry.area.sum() / 1e4),
               "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()), "cells_deficit": int((g.net < 0).sum()),
               "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Greater Pittsburgh: {len(members)} municipalities, {len(p):,} lots, tax ${summary['tax_total'] / 1e6:,.0f}M; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")


if __name__ == "__main__":
    build()
