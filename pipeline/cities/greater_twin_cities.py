"""The Twin Cities (the seven metro counties) on one map: Minneapolis and Saint Paul as on their own maps, with every
suburban city in the seven counties (Anoka, Carver, Dakota, Hennepin, Ramsey, Scott, Washington), each with its own property tax and spending, spread over its own lots and streets
and scaled to its own tax, so each still adds up to zero. Townships are left out.

- Minneapolis and Saint Paul: their own builders (2026 levies and budgets).
- The suburbs: the State Auditor's 2023 city finances (cired_23_data.xlsx, governmental funds): each city's tax rate is
  its levy over its net tax capacity, so each parcel's city tax is its tax capacity (the Metropolitan Council's regional
  parcel layer) times that rate; spending by function: street and highway administration, maintenance, snow and ice,
  engineering and lighting along the streets; parks and recreation and debt service (principal and interest) over all
  lots; the rest of current spending (general government, police, fire, ambulance, sanitation, libraries, health,
  housing, economic development and the like) over taxed lots with buildings. A city that reaches into another county
  keeps the share of its spending that its parcels here carry of its tax capacity.

Homes: Ramsey County's dwelling units from the roll; Hennepin County's suburbs from the 2020 census blocks. Streets:
the Census Bureau's 2025 roads for the two counties.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.metc_fetch ALL 3 hennepin   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.metc_fetch ALL 4 ramsey     # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.greater_twin_cities
"""
from __future__ import annotations

import re

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely

from ..common import classify, RAW, WEB, census_blocks, census_homes, grid, groups_table, spread, write_grid, write_json
from . import minneapolis as M
from . import saint_paul as S

SLUG, CRS = "greater-twin-cities", M.CRS
LABELS = {"houses": "Houses, duplexes and townhouses", "condos": "Condominiums and co-operatives", "apartments": "Apartment buildings",
          "commercial": "Commercial", "industrial": "Industrial", "exempt": "Exempt and public land", "vacant": "Vacant land", "other": "Railways, utilities and other"}
CLASS = M.CLASS
STREET_COLS = ["Street & Highway Administration", "Street & Highway Maintenance", "Snow and Ice Removal", "Street & Highway Engineering", "Street Lighting"]
EVERY_COLS = ["Park & Recreation Current Expend", "Bond Principal Payments", "Other Long-term Debt Principal Payments", "Interest Payments & Fiscal Charges"]
TAXED_COLS = ["Governing Board Current Expend", "Administration and Finance Current Expend", "All Other General Government Current Expend",
              "Police/Sheriff Current Expend", "Corrections Current Expend", "Ambulance Current Expend", "Fire Current Expend",
              "All Other Public Safety Current Expend", "Refuse Collection and Disposal Current Expend", "All Other Sanitation Current Expend",
              "Human Service Income Maintenance", "Human Services Social Services", "All Other Human Services Current Expenditures", "Health Current Expend",
              "Library current Expenditures", "Housing & Urban Redevelopment Current Expend", "Economic Development Current Expenditures",
              "Conservation of Natural Resources Current Expend", "Airport Current Expend", "Transit Current Expend", "Cemetery Current Expend",
              "Unallocated Pension costs", "Unallocated Insurance Costs", "All Other Current Expend"]
COUNTIES = {"hennepin": ("053", "tl_2025_27053_roads.zip"), "ramsey": ("123", "tl_2025_27123_roads.zip"), "anoka": ("003", "tl_2025_27003_roads.zip"),
            "carver": ("019", "tl_2025_27019_roads.zip"), "dakota": ("037", "tl_2025_27037_roads.zip"), "scott": ("139", "tl_2025_27139_roads.zip"),
            "washington": ("163", "tl_2025_27163_roads.zip")}


def key(name: str) -> str:
    n = str(name).lower().replace("st. ", "saint ").replace("st ", "saint ")
    return re.sub(r"[^a-z]", "", n)


def group(u: str) -> str:
    """Both counties' use classes: Ramsey's carry Minnesota's class codes, Hennepin's are plain names."""
    s = str(u)
    if s[:1].isdigit():
        return S.group(s)
    if s in ("", "None", "nan"):
        return "exempt"
    return M.group(s)


def suburb_lots(p: gpd.GeoDataFrame, rate: float) -> gpd.GeoDataFrame:
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    # Dakota County writes -9999 for a value it doesn't have: a missing value, not a number (read as one, it gave
    # 6,404 parcels a large negative tax)
    raw = lambda c: pd.to_numeric(p[c], errors="coerce").where(lambda v: v != -9999)  # noqa: E731
    p = p.copy()
    p["value"], p["land"], p["ntc"] = raw("EMV_TOTAL").fillna(0).clip(lower=0), raw("EMV_LAND").fillna(0).clip(lower=0), raw("TAX_CAPAC")
    p["built"] = raw("EMV_BLDG").fillna(0) > 0
    p["group"] = p["USECLASS1"].map(group)
    exempt = p["TAX_EXEMPT"].astype(str).eq("Y")
    p.loc[exempt, "group"] = "exempt"
    # tax capacity missing, or below zero (Carver records some commercial and industrial parcels' capacity net of an
    # adjustment, negative though they pay tax): the city's median ratio of capacity to market value for the same use,
    # times the parcel's market value; nothing where the market value is missing too
    ok = p["ntc"].notna() & (p["ntc"] >= 0) & (p["value"] > 0) & ~exempt
    ratio = (p.loc[ok, "ntc"] / p.loc[ok, "value"]).groupby(p.loc[ok, "group"]).median()
    # only the placeholder and the negative records: a capacity simply left blank stays nothing, as before (a blank can
    # mark a parcel that pays no tax, and Scott County leaves every parcel's blank)
    placeholder = pd.to_numeric(p["TAX_CAPAC"], errors="coerce").eq(-9999)
    bad = ~exempt & (placeholder | (p["ntc"] < 0))
    if bad.any():
        p.loc[bad, "ntc"] = p.loc[bad, "group"].map(ratio).fillna(float(ratio.median()) if len(ratio) else 0.0) * p.loc[bad, "value"]
        est = bad & (p["value"] > 0) & p["group"].map(ratio).notna()
        print(f"    {int(bad.sum()):,} parcels with the -9999 placeholder or a negative tax capacity: {int(est.sum()):,} estimated from their market value, the rest untaxed", flush=True)
    p["ntc"] = p["ntc"].fillna(0).clip(lower=0)
    p.loc[exempt, "ntc"] = 0.0
    p["homes_roll"] = num("NUM_UNITS").where(p["group"].isin(["houses", "condos", "apartments"]) & p["units_roll"], 0.0)  # counties that count dwellings
    p["key"] = p.geometry.normalize().to_wkb(hex=True)
    n = p.groupby("key")["COUNTY_PIN"].transform("size")
    p.loc[(n > 1) & p["group"].eq("houses"), "group"] = "condos"
    agg = p.groupby("key").agg(value=("value", "sum"), land=("land", "max"), ntc=("ntc", "sum"), built=("built", "any"), homes_roll=("homes_roll", "sum"),
                               units_roll=("units_roll", "all"), group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    out = gpd.GeoDataFrame(agg.reset_index(drop=True), geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    out = out[out.geometry.area > 0].reset_index(drop=True)
    out["tax"] = out["ntc"] * rate
    out.loc[(out["tax"] <= 0) & ~out["group"].isin(["vacant", "other"]), "group"] = "exempt"
    return out


def roads(county: str) -> gpd.GeoDataFrame:
    fips, name = COUNTIES[county]
    f = RAW / "minnesota" / name
    if not f.exists():
        r = requests.get(f"https://www2.census.gov/geo/tiger/TIGER2025/ROADS/{name}", timeout=600, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        f.write_bytes(r.content)
    r = gpd.read_file(f"zip://{f}")
    return r[r["MTFCC"].isin({"S1200", "S1400", "S1730"})].to_crs(CRS)


def clip(rd: gpd.GeoDataFrame, p: gpd.GeoDataFrame) -> gpd.GeoSeries:
    mask = shapely.simplify(p.geometry.buffer(60).union_all(), 20)
    x0, y0, x1, y1 = p.total_bounds
    return gpd.clip(rd.cx[x0 - 100:x1 + 100, y0 - 100:y1 + 100], mask).geometry


def build() -> None:
    osa = pd.read_excel(RAW / "minnesota" / "cired.xlsx", "Governmental Funds")
    for c in STREET_COLS + EVERY_COLS + TAXED_COLS + ["TaxLevy*", "TaxCap*"]:
        osa[c] = pd.to_numeric(osa[c], errors="coerce").fillna(0)
    osa["k"] = osa["Entity Name"].map(key)
    osa = osa.drop_duplicates("k").set_index("k")
    members = []
    p = M.lots()
    p["homes"] = census_homes(p, census_blocks("27", ("053",), CRS))
    total = sum(M.SHARES.values())
    members.append(("MPLS", "Minneapolis", p, clip(gpd.GeoDataFrame(geometry=M.streets(), crs=CRS), p), {k: M.LEVY * v / total for k, v in M.SHARES.items()}))
    p = S.lots()
    members.append(("STP", "Saint Paul", p, clip(gpd.GeoDataFrame(geometry=S.streets(), crs=CRS), p), dict(S.SPEND)))  # as their own maps clip them
    allp, rds = [], []
    for county in COUNTIES:
        f = RAW / county / "parcels.parquet"
        if not f.exists():
            continue
        par = gpd.read_parquet(f).to_crs(CRS)
        par["units_roll"] = pd.to_numeric(par["NUM_UNITS"], errors="coerce").fillna(0).sum() > 0.5 * len(par)  # does this county count dwellings?
        allp.append(par)
        rds.append(roads(county))
        print(f"  {county}: {len(par):,} parcels; dwelling units {'from the roll' if par['units_roll'].iat[0] else 'from the census'}", flush=True)
    par = gpd.GeoDataFrame(pd.concat(allp, ignore_index=True), geometry="geometry", crs=CRS)
    rd = gpd.GeoDataFrame(pd.concat(rds, ignore_index=True), geometry="geometry", crs=CRS)
    blocks = census_blocks("27", tuple(v[0] for v in COUNTIES.values()), CRS)
    for city, sub in par.groupby("CTU_NAME"):
        if city in ("Minneapolis", "Saint Paul"):
            continue
        if key(city) not in osa.index:
            print(f"  {city}: not in the Auditor's city data (a township or unorganized territory), left out")
            continue
        r = osa.loc[key(city)]
        if r["TaxLevy*"] <= 0 or r["TaxCap*"] <= 0:
            print(f"  {city}: no levy or tax capacity, left out")
            continue
        lots = suburb_lots(sub, r["TaxLevy*"] / r["TaxCap*"])
        if lots.empty or lots["tax"].sum() <= 0:
            continue
        share = min(1.0, lots["ntc"].sum() / r["TaxCap*"])  # a city reaching beyond the seven counties keeps its share here
        spend = {"streets": float(r[STREET_COLS].sum()) * share, "every_lot": float(r[EVERY_COLS].sum()) * share,
                 "taxed_lot": float(r[TAXED_COLS].sum()) * share}
        census = census_homes(lots, blocks)
        lots["homes"] = np.where(lots["units_roll"], lots["homes_roll"], census)
        members.append((f"C-{key(city)[:14]}", f"{city}{'' if share > 0.98 else ' (part)'}", lots, clip(rd, lots), spend))
    parts, out = [], []
    for code, name, p, streets, spend in members:
        p = p.reset_index(drop=True)
        p["taxed"] = p["tax"] > 0
        p["served"] = p["taxed"] & p["built"].astype(bool) & (p["group"] != "vacant")
        if sum(spend.values()) <= 0 or not p["taxed"].any():
            print(f"  {name}: no spending or no taxed lots, left out")
            continue
        cost, info = spread(p, gpd.GeoSeries(streets, crs=CRS), spend)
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
    meta = {"slug": SLUG, "name": "The Twin Cities", "country": "United States", "centre": [44.97, -93.2], "year": 2026, "currency": "USD", "heights": False,
            "all_label": f"All {len(out)} cities", "member_noun": "City",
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
    print(f"The Twin Cities: {len(out)} cities, {len(p):,} lots, tax ${summary['tax_total'] / 1e6:,.0f}M; {len(g):,} squares, {summary['cells_surplus']:,} above zero")


if __name__ == "__main__":
    build()
