"""Greater Boston on one map: the Metropolitan Area Planning Council's 101 cities and towns, each with its own FY2025
property tax and spending from the Division of Local Services (the levy and tax rates by class; the Schedule A general
fund), spread over its own lots and streets and scaled to its own tax, so each still adds up to zero.

Lots: Boston's from boston.py (its own assessing file, each parcel's FY2026 tax, scaled to its FY2025 real property
levy); every other municipality's from MassGIS's property tax parcels (each town's zip, mass_fetch.py), condominium units summed onto
their building's outline. A parcel's tax is its assessed value times its class's FY2025 rate (residential, open space,
commercial, industrial: Massachusetts lets each municipality tax business at a higher rate), scaled so each
municipality's parcels carry its real property levy (the personal property levy has no parcels). Spending: public works
along the streets; culture and recreation and debt service over all lots; general government, public safety, human
services, fixed costs (pensions and insurance) and other over taxed lots with buildings. Education is left out, as
boston.py leaves out Boston's schools: the towns run their schools from the general fund, but schools are separate
districts with their own levies in the other cities. The intergovernmental assessments (the MBTA, charter school
tuition and the state's other charges) are left out too. Streets: the Census Bureau's TIGER/Line 2025 roads for the
region's counties.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.mass_fetch   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.greater_boston
"""
from __future__ import annotations

import glob

import geopandas as gpd
import pandas as pd
import requests
import shapely

from ..common import classify, census_blocks, census_homes, RAW, TOWER_STOREYS, WEB, grid, groups_table, spread, write_grid, write_json
from . import boston as B
from .mass_fetch import towns

SLUG, CRS = "greater-boston", B.CRS
DIR = RAW / "massachusetts"
COUNTIES = ["25025", "25017", "25021", "25009", "25023", "25027", "25005"]  # Suffolk, Middlesex, Norfolk, Essex, Plymouth, Worcester, Bristol
KEEP = {"S1200", "S1400", "S1730"}
STREETS, EVERY = ["Public Works"], ["Culture and Recreation", "Debt Service"]
TAXED = ["General Government", "Public Safety", "Human Services", "Fixed Costs", "Other Expenditures"]



_blocks = None


def BLOCKS():
    global _blocks
    if _blocks is None:
        _blocks = census_blocks("25", ('025', '017', '021', '009', '023', '027', '005'), CRS)
    return _blocks

def group(code: str) -> str:
    c = str(code or "").strip()[:3]
    if not c.isdigit():
        return "other"
    n = int(c)
    if c.startswith("0"):
        return "mixed"
    if n in (101, 103, 104, 105, 109):
        return "houses"
    if n in (102, 199):  # condominium units, and their parking and storage units
        return "condos"
    if 111 <= n <= 114 or 121 <= n <= 127:  # apartments, and rooming houses, dormitories and other group quarters
        return "apartments"
    if n in (106, 130, 131, 132, 390, 391, 392, 440, 441, 442):
        return "land"
    if n == 140:  # child care
        return "commercial"
    if 100 <= n < 200:  # any other residential code
        return "houses"
    if 300 <= n < 400:
        return "commercial"
    if 400 <= n < 500:
        return "industrial"
    if 900 <= n < 1000:
        return "exempt"
    return "other"


def rate_class(code: str) -> str:
    """The class whose rate a parcel pays: mixed uses by their first-named class (01x residential, 03x commercial)."""
    c = str(code or "").strip()[:3]
    if not c.isdigit():
        return "R"
    if c.startswith("0"):
        return {"1": "R", "2": "O", "3": "C", "4": "I"}.get(c[1], "R")
    return {"1": "R", "2": "O", "3": "C", "4": "I"}.get(c[0], "R")


def read_town(tid: int) -> gpd.GeoDataFrame:
    """A town's assessor records on its tax parcel polygons, from its MassGIS zip (file names carry their vintage,
    e.g. M049TaxPar_CY25_FY26.shp): one row per record, so condominium units are stacked on their building."""
    import re
    import zipfile

    import pyogrio
    path = DIR / "zips" / f"M{tid:03d}.zip"
    names = zipfile.ZipFile(path).namelist()
    tax = next(n for n in names if re.search(r"taxpar[^/]*\.shp$", n, re.I))
    ass = next(n for n in names if re.search(r"assess[^/]*\.dbf$", n, re.I))
    t = pyogrio.read_dataframe(f"zip://{path}!{tax}", columns=["LOC_ID", "POLY_TYPE"])
    a = pyogrio.read_dataframe(f"zip://{path}!{ass}", read_geometry=False, columns=["LOC_ID", "TOTAL_VAL", "LAND_VAL", "BLDG_VAL", "USE_CODE", "UNITS", "STORIES", "BLD_AREA"])
    t = t[t["LOC_ID"].notna()].dissolve(by="LOC_ID").reset_index()[["LOC_ID", "geometry"]]
    return gpd.GeoDataFrame(a.merge(t, on="LOC_ID", how="inner"), geometry="geometry", crs=t.crs)


def town_lots(tid: int, rates: pd.Series) -> gpd.GeoDataFrame:
    g = read_town(tid)
    if g.empty:
        return g
    g = g.to_crs(CRS)
    num = lambda c: pd.to_numeric(g[c], errors="coerce").fillna(0)  # noqa: E731
    g["value"], g["land"], g["bldg"] = num("TOTAL_VAL"), num("LAND_VAL"), num("BLDG_VAL")
    g["storeys"] = pd.to_numeric(g["STORIES"].astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce").fillna(0)
    g["floor"] = num("BLD_AREA") * 0.092903  # gross building area, square feet to m² (UNITS is too unevenly kept between towns for homes)
    g["group"] = g["USE_CODE"].map(group)
    g["rc"] = g["USE_CODE"].map(rate_class)
    g["raw_tax"] = g["value"] * g["rc"].map(lambda c: rates.get(c, rates.get("R", 0))) / 1000
    g.loc[g["group"].eq("exempt"), "raw_tax"] = 0.0
    g["key"] = g["LOC_ID"].fillna("").astype(str)
    g.loc[g["key"] == "", "key"] = g.geometry.normalize().to_wkb(hex=True)
    agg = g.groupby("key").agg(value=("value", "sum"), land=("land", "max"), built=("bldg", lambda s: (s > 0).any()), storeys=("storeys", "max"),
                               raw_tax=("raw_tax", "sum"), floor=("floor", "sum"), rcs=("rc", lambda s: "C" if s.isin(["C", "I"]).any() and not s.eq("R").any() else "R"),
                               group=("group", lambda s: "condos" if (s == "condos").any() else s.mode().iat[0]))
    out = gpd.GeoDataFrame(agg, geometry=g.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS).reset_index(drop=True)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    return out[out.geometry.area > 0].reset_index(drop=True)


def roads() -> gpd.GeoDataFrame:
    parts = []
    for c in COUNTIES:
        f = DIR / f"tl_roads_{c}.zip"
        if not f.exists():
            r = requests.get(f"https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_{c}_roads.zip", timeout=600)
            r.raise_for_status()
            f.write_bytes(r.content)
        r = gpd.read_file(f"zip://{f}")
        parts.append(r[r["MTFCC"].isin(KEEP)])
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=parts[0].crs).to_crs(CRS)


def clip(rd: gpd.GeoDataFrame, p: gpd.GeoDataFrame) -> gpd.GeoSeries:
    mask = shapely.simplify(p.geometry.buffer(60).union_all(), 20)
    x0, y0, x1, y1 = p.total_bounds
    return gpd.clip(rd.cx[x0 - 100:x1 + 100, y0 - 100:y1 + 100], mask).geometry


def build() -> None:
    ex = pd.read_excel(DIR / "genfund_expenditures_2025.xlsx").set_index("DOR Code")
    levy = pd.read_excel(DIR / "levy_by_class_2025.xlsx").set_index("DOR Code")
    rates = pd.read_excel(DIR / "tax_rates_by_class_2025.xlsx").set_index("DOR Code")
    ex.columns = [c.strip() for c in ex.columns]
    levy.columns = [c.strip() for c in levy.columns]
    for t in (ex, levy, rates):  # the exports' DOR codes come as text ('001') or as numbers
        t.index = pd.to_numeric(t.index, errors="coerce").astype("Int64")
    rd = roads()
    parts, members = [], []
    for tid, name in sorted(towns().items(), key=lambda kv: (kv[1] != "Boston", kv[1])):
        if tid not in ex.index or tid not in levy.index:
            print(f"  {name}: left out (no FY2025 Schedule A or levy)")
            continue
        real_levy = float(levy.loc[tid, ["Residential Levy", "Open Space Levy", "Commercial Levy", "Industrial Levy"]].sum())
        if name == "Boston":
            p, _, _ = B.lots()
            p = p.to_crs(CRS).copy()
            p["raw_tax"], p["built"] = p["tax"], p["value"] - p["land"] > 0
            p["storeys"] = p.get("storeys", 0.0)
        else:
            r = rates.loc[tid]
            p = town_lots(tid, pd.Series({"R": r["Residential"], "O": r["Open Space"] or r["Residential"], "C": r["Commercial"], "I": r["Industrial"]}))
        if p.empty or p["raw_tax"].sum() <= 0:
            print(f"  {name}: left out (no parcels)")
            continue
        p["tax"] = p["raw_tax"] * real_levy / p["raw_tax"].sum()
        p.loc[p["tax"] <= 0, "group"] = "exempt"
        p["taxed"] = p["tax"] > 0
        p["served"] = p["taxed"] & p["built"].astype(bool) & (p["group"] != "land")
        row = ex.loc[tid]
        spend = {"streets": float(row[STREETS].sum()), "every_lot": float(row[EVERY].sum()), "taxed_lot": float(row[TAXED].sum())}
        imputed = not sum(v for v in spend.values() if v == v) > 0
        if imputed:  # a town whose Schedule A shows no spending (Hudson's is all zeros): the region's median split between the
            # three rules, since its costs are scaled to its own tax anyway (without this, every lot's cost was 0 x infinity)
            tot = ex[STREETS].sum(axis=1) + ex[EVERY].sum(axis=1) + ex[TAXED].sum(axis=1)
            ok = tot > 0
            spend = {"streets": float((ex.loc[ok, STREETS].sum(axis=1) / tot[ok]).median()), "every_lot": float((ex.loc[ok, EVERY].sum(axis=1) / tot[ok]).median()),
                     "taxed_lot": float((ex.loc[ok, TAXED].sum(axis=1) / tot[ok]).median())}
            print(f"  {name}: no spending in its Schedule A; the region's median split between the rules is used", flush=True)
        p["homes"] = census_homes(p, BLOCKS())  # 2020 census housing units by block (common.census_homes)
        cost, info = spread(p, clip(rd, p), spend)
        k = p["tax"].sum() / cost.sum()
        p["cost"] = cost * k
        p["net"] = p["tax"] - p["cost"]
        p["cls"] = p["group"].map(B.CLASS).fillna("other")
        p = classify(p, other_group="other", homes_by_lot=False)  # subgroups; transport and utilities to other
        p.loc[p["cls"].eq("multi") & (p["storeys"] >= TOWER_STOREYS), "cls"] = "tower"
        code = f"{tid:03d}"
        p["mun"] = code
        groups = groups_table(p, B.LABELS)
        for x in groups:
            x["class"] = B.CLASS.get(x["key"], "other")
        box = gpd.GeoSeries([p.geometry.union_all().envelope], crs=CRS).to_crs(4326).total_bounds
        members.append({"spending_imputed": bool(imputed), "code": code, "name": name, "tax_total": float(p["tax"].sum()), "lot_ha": float(p.geometry.area.sum() / 1e4), "cost_to_tax": k,
                        "budget": {**info, **spend}, "groups": groups, "box": [round(float(v), 4) for v in box]})
        parts.append(p[[c for c in ["tax", "cost", "net", "value", "land", "cls", "group", "mun", "geometry", "floor", "homes", "sub", "f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"] if c in p]])
        houses = next((x for x in groups if x["key"] == "houses"), {})
        print(f"  {name}: {len(p):,} lots, tax ${p['tax'].sum() / 1e6:,.1f}M, spending ${info['total'] / 1e6:,.1f}M "
              f"({info['placed_pct']:.0f}% of street points placed); houses {houses.get('ratio') or 0:.2f}", flush=True)
    p = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=CRS)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Greater Boston", "country": "United States", "centre": [42.36, -71.12], "year": 2025, "currency": "USD", "heights": True,
            "all_label": f"All {len(members)} cities and towns", "members": [{"code": x["code"], "name": x["name"], "box": x["box"]} for x in members]}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, B.LABELS)
    for x in groups:
        x["class"] = B.CLASS.get(x["key"], "other")
    total = sum(x["budget"]["total"] for x in members)
    summary = {**{k: v for k, v in meta.items() if k != "members"}, "region": True, "members": members, "tax_total": float(p["tax"].sum()),
               "budget": {"total": float(total)}, "cost_to_tax": float(p["tax"].sum() / total), "left_out": 0.0, "lot_ha": float(p.geometry.area.sum() / 1e4),
               "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()), "cells_deficit": int((g.net < 0).sum()),
               "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Greater Boston: {len(members)} cities and towns, {len(p):,} lots, tax ${summary['tax_total'] / 1e6:,.0f}M; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")


if __name__ == "__main__":
    build()
