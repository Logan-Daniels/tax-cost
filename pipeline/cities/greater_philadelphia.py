"""Greater Philadelphia (Pennsylvania side, the counties with open rolls) on one map: Philadelphia with the
municipalities of Montgomery and Chester counties, each with its own property tax and spending, spread over its own lots
and streets and scaled to its own tax, so each still adds up to zero. Delaware and Bucks counties publish no open
assessment rolls and are left out, as is the New Jersey side.

- Philadelphia: philadelphia.py's lots (each property's City tax) against its FY2027 General Fund.
- Montgomery and Chester municipalities: their 2024 (or, where they hadn't filed, 2023) real estate tax and spending by function from the Department of
  Community and Economic Development's statewide municipal annual financial reports (as greater_pittsburgh.py), the tax
  shared by assessed value over the county's parcels (pa_fetch.py), each parcel placed in its borough or township by
  location (the Census Bureau's 2025 county subdivisions, which are Pennsylvania's municipalities).
- Homes: Montgomery's living units from its assessment data; Philadelphia's and Chester's from the 2020 census blocks.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.pa_fetch   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.greater_philadelphia
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import requests
import shapely

from ..common import classify, RAW, WEB, census_blocks, census_homes, grid, groups_table, spread, write_grid, write_json
from . import greater_pittsburgh as GP
from . import philadelphia as P

SLUG, CRS = "greater-philadelphia", P.CRS
FIPS = {"101": "Philadelphia", "091": "Montgomery", "029": "Chester"}
KEEP = {"S1200", "S1400", "S1730"}
LABELS = {"houses": "Houses", "condos": "Condominiums", "apartments": "Apartment buildings (five or more units)", "commercial": "Commercial",
          "industrial": "Industrial", "exempt": "Exempt and public land", "farm": "Agricultural", "vacant": "Vacant land", "mixed": "Mixed use", "other": "Utilities and other"}
CLASS = {"houses": "houses", "condos": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial", "exempt": "public",
         "farm": "other", "vacant": "vacant", "mixed": "commercial", "other": "other"}


def subdivisions() -> gpd.GeoDataFrame:
    s = pyogrio.read_dataframe(f"zip://{RAW / 'census' / 'tl_2025_42_cousub.zip'}", columns=["COUNTYFP", "NAME", "NAMELSAD"])
    s = s[s["COUNTYFP"].isin(list(FIPS))].to_crs(CRS)
    s["kind"] = s["NAMELSAD"].str.lower().map(lambda n: "City" if n.endswith("city") else "Township" if "township" in n else "Borough")
    s["k"] = s["NAME"].map(GP.key)
    return s


def place(lots: gpd.GeoDataFrame, subs: gpd.GeoDataFrame) -> pd.Series:
    pts = gpd.GeoDataFrame(geometry=lots.geometry.representative_point(), crs=lots.crs)
    j = gpd.sjoin(pts, subs[["kind", "k", "COUNTYFP", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated()]
    return (j["COUNTYFP"].fillna("") + "|" + j["kind"].fillna("") + "|" + j["k"].fillna("")).reindex(lots.index)


def montgomery_lots() -> gpd.GeoDataFrame:
    par = gpd.read_parquet(RAW / "montgomery_pa" / "parcels.parquet").to_crs(CRS)
    par["pin"] = par["TAXPIN"].astype(str).str.strip()
    a = pd.read_parquet(RAW / "montgomery_pa" / "assessment.parquet")
    a["pin"] = a["PARCEL_NUMBER"].astype(str).str.strip()
    a["value"] = pd.to_numeric(a["TOTAL_ASSESSMENT"], errors="coerce").fillna(0)
    units = pd.to_numeric(a["LIV_UNITS"], errors="coerce").fillna(0)
    cls = a["CLASS"].astype(str).str.strip()
    # (UNIT is a segment of the parcel numbering, filled on every record, not a condominium's unit number)
    a["group"] = np.select([cls.eq("R") & (units >= 5), cls.eq("R"), cls.eq("C"), cls.eq("I"), cls.eq("E"), cls.eq("A")],
                           ["apartments", "houses", "commercial", "industrial", "exempt", "farm"], "other")
    a["homes"] = units.where(cls.eq("R"), 0.0)
    by = a.groupby("pin").agg(value=("value", "sum"), homes=("homes", "sum"), group=("group", lambda g: g.mode().iat[0]))
    par = par.dissolve(by="pin").reset_index()[["pin", "geometry"]]
    out = par.merge(by, left_on="pin", right_index=True, how="left").fillna({"value": 0.0, "homes": 0.0, "group": "exempt"})
    # condominium units are parcels of their own stacked on their building's outline: one lot per outline, summed
    out["key"] = out.geometry.normalize().to_wkb(hex=True)
    n = out.groupby("key")["pin"].transform("size")
    out.loc[(n > 1) & out["group"].eq("houses"), "group"] = "condos"
    agg = out.groupby("key").agg(value=("value", "sum"), homes=("homes", "sum"), group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    out = gpd.GeoDataFrame(agg.reset_index(drop=True), geometry=out.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    out["land"], out["built"] = 0.0, out["group"].ne("vacant")
    print(f"Montgomery: {len(a):,} assessments, {a['pin'].isin(set(par['pin'])).mean() * 100:.1f}% on {len(out):,} parcels")
    return out[out.geometry.area > 0].reset_index(drop=True)


def chester_lots() -> gpd.GeoDataFrame:
    c = gpd.read_parquet(RAW / "chester" / "parcels.parquet").to_crs(CRS)
    num = lambda k: pd.to_numeric(c[k], errors="coerce").fillna(0)  # noqa: E731
    c["value"], c["land"] = num("TOT_ASSESS"), num("LOT_ASSESS")
    c["built"] = num("PROP_ASSESS") > 0
    cls = c["CLASS"].astype(str).str.strip()
    c["group"] = np.select([cls.eq("R"), cls.eq("C"), cls.eq("E"), cls.isin(["F", "A"]), cls.eq("U")], ["houses", "commercial", "exempt", "farm", "other"], "other")
    c.loc[c["group"].isin(["houses", "commercial"]) & ~c["built"], "group"] = "vacant"
    c["key"] = c.geometry.normalize().to_wkb(hex=True)  # condominium units stacked on their building's outline
    n = c.groupby("key")["UPI"].transform("size")
    c.loc[(n > 1) & c["group"].eq("houses"), "group"] = "condos"
    by = c.groupby("key").agg(value=("value", "sum"), land=("land", "max"), built=("built", "any"),
                              group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    out = gpd.GeoDataFrame(by.reset_index(drop=True), geometry=c.drop_duplicates("key").set_index("key").geometry.reindex(by.index).values, crs=CRS)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    return out[out.geometry.area > 0].reset_index(drop=True)


def roads() -> gpd.GeoDataFrame:
    parts = []
    for c in FIPS:
        f = RAW / "census" / f"tl_roads_42{c}.zip"
        if not f.exists():
            r = requests.get(f"https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_42{c}_roads.zip", timeout=600, headers={"User-Agent": "Mozilla/5.0"})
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
    subs = subdivisions()
    afr = pd.read_excel(GP.DIR / "statewide_muni_afr_2024.xls", engine="xlrd")
    afr = afr[afr["County Name"].astype(str).str.upper().isin(["MONTGOMERY", "CHESTER"])].copy()
    # a municipality that hadn't filed its 2024 report (blank, not zero: Cheltenham, West Conshohocken, New Garden, South
    # Coatesville) takes its 2023 one (statewide_muni_afr_2023.xls, the same DCED report for the year before)
    keys = afr["County Name"].astype(str).str.upper() + "|" + afr["Municipality Name"].astype(str).str.upper()
    for year in (2023, 2022):  # the latest year each has filed
        old = pd.read_excel(GP.DIR / f"statewide_muni_afr_{year}.xls", engine="xlrd")
        old = old.set_index(old["County Name"].astype(str).str.upper() + "|" + old["Municipality Name"].astype(str).str.upper())
        for i in afr.index[afr["Real Estate Tax Revenues"].isna()]:
            if keys[i] in old.index and pd.notna(old.loc[keys[i], "Real Estate Tax Revenues"]):
                for col in GP.STREETS + GP.EVERY + GP.TAXED + ["Real Estate Tax Revenues"]:
                    afr.loc[i, col] = old.loc[keys[i], col]
                print(f"  {afr.loc[i, 'Municipality Name']}: {year} report (no later filing)")
    afr["fips"] = afr["County Name"].astype(str).str.upper().map({"MONTGOMERY": "091", "CHESTER": "029"})
    afr["kind"] = afr["Municipality Type"].map(lambda t: "City" if "City" in str(t) else "Township" if "Township" in str(t) else "Borough")
    afr["k"] = afr["Municipality Name"].map(GP.key)
    for col in GP.STREETS + GP.EVERY + GP.TAXED + ["Real Estate Tax Revenues"]:
        afr[col] = pd.to_numeric(afr[col], errors="coerce").fillna(0)
    afr["where"] = afr["fips"] + "|" + afr["kind"] + "|" + afr["k"]
    county = pd.concat([montgomery_lots(), chester_lots()], ignore_index=True)
    county = gpd.GeoDataFrame(county, geometry="geometry", crs=CRS)
    county["where"] = place(county, subs)
    rd = roads()
    blocks = census_blocks("42", ("101", "091", "029"), CRS)
    parts, out = [], []
    phl, _ = P.lots()
    phl = phl.to_crs(CRS).copy()
    members = [("PHL", "Philadelphia", phl, None)] + [(f"{r['fips']}-{i:02d}", r["Municipality Name"].title().replace(" Twp", " Township").replace(" Boro", " Borough"),
                                                       county[county["where"] == r["where"]].copy(), r) for i, (_, r) in enumerate(afr.iterrows())]
    for code, name, p, r in members:
        if p.empty:
            print(f"  {name}: no parcels placed, left out")
            continue
        p = p.reset_index(drop=True)
        if r is None:
            spend = {"streets": P.STREETS * 1e6, "every_lot": P.EVERY_LOT * 1e6, "taxed_lot": (P.TOTAL - P.SCHOOLS - P.STREETS - P.EVERY_LOT) * 1e6}
        else:
            if r["Real Estate Tax Revenues"] <= 0:
                print(f"  {name}: no real estate tax, left out")
                continue
            spend = {"streets": float(r[GP.STREETS].sum()), "every_lot": float(r[GP.EVERY].sum()), "taxed_lot": float(r[GP.TAXED].sum())}
            base = p["value"].where(p["group"] != "exempt", 0.0)
            p["tax"] = base * r["Real Estate Tax Revenues"] / base.sum() if base.sum() > 0 else 0.0
        if "homes" not in p or p["homes"].sum() == 0:
            p["homes"] = census_homes(p, blocks)
        p.loc[p["tax"] <= 0, "group"] = "exempt"
        p["taxed"] = p["tax"] > 0
        p["served"] = p["taxed"] & p["built"].astype(bool) & (p["group"] != "vacant")
        if sum(spend.values()) <= 0 or not p["taxed"].any():
            print(f"  {name}: no spending or no taxed lots, left out")
            continue
        cost, info = spread(p, clip(rd, p), spend)
        k = p["tax"].sum() / cost.sum()
        p["cost"] = cost * k
        p["net"] = p["tax"] - p["cost"]
        p["cls"] = p["group"].map(CLASS).fillna("other")
        p = classify(p, other_group="other", homes_by_lot=False)  # subgroups; transport and utilities to other
        p["mun"] = code
        groups = groups_table(p, LABELS)
        for x in groups:
            x["class"] = CLASS.get(x["key"], "other")
        box = gpd.GeoSeries([p.geometry.union_all().envelope], crs=CRS).to_crs(4326).total_bounds
        out.append({"code": code, "name": name, "tax_total": float(p["tax"].sum()), "lot_ha": float(p.geometry.area.sum() / 1e4), "cost_to_tax": k,
                    "budget": {**info, **spend}, "groups": groups, "box": [round(float(v), 4) for v in box]})
        parts.append(p[[c for c in ["tax", "cost", "net", "value", "land", "cls", "group", "mun", "geometry", "homes", "sub", "f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"] if c in p]])
        houses = next((x for x in groups if x["key"] == "houses"), {})
        print(f"  {name}: {len(p):,} lots, tax ${p['tax'].sum() / 1e6:,.1f}M, spending ${info['total'] / 1e6:,.1f}M; houses {houses.get('ratio') or 0:.2f}; "
              f"homes {p['homes'].sum():,.0f}", flush=True)
    p = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=CRS)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Greater Philadelphia", "country": "United States", "centre": [40.05, -75.3], "year": 2026, "currency": "USD", "heights": False,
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
    print(f"Greater Philadelphia: {len(out)} members, {len(p):,} lots, tax ${summary['tax_total'] / 1e6:,.0f}M; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")


if __name__ == "__main__":
    build()
