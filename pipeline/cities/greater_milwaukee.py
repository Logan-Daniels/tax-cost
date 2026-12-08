"""Greater Milwaukee on one map: Milwaukee County's 19 municipalities (10 cities and 9 villages), each with its own 2024
general property tax and spending from the Wisconsin Department of Revenue's County and Municipal Revenues and
Expenditures report (the municipalities' Municipal Financial Report forms), spread over its own lots and streets and
scaled to its own tax, so each still adds up to zero.

Lots: the City of Milwaukee's from milwaukee.py (its own parcel file, with land use codes); the suburbs' from the
Wisconsin Statewide Parcel Map (V12, 2026), whose only land use is the state's assessment class: residential (houses of
one to three units and condominiums), commercial (business and apartment buildings of four or more units),
manufacturing, agricultural and forest, undeveloped, and the exempt classes; each municipality's tax by assessed value
(Wisconsin's uniformity clause). Spending: highway maintenance and administration, road-related facilities and
sanitation (solid waste and other) along the streets; parks and recreation and debt service over all lots; general
government, public safety (police, fire, ambulance and other), health and human services, culture and education,
conservation and development and all other over taxed lots with buildings. Highway construction and other
transportation (airports, transit, parking) are left out; the other lines include their capital outlay, as reported.
Streets: the Census Bureau's TIGER/Line 2025 roads for Milwaukee County.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.greater_milwaukee
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import pandas as pd
import requests
import shapely

from ..common import classify, census_blocks, census_homes, RAW, TOWER_STOREYS, WEB, grid, groups_table, spread, write_grid, write_json
from . import milwaukee as M

SLUG, CRS = "greater-milwaukee", M.CRS
DIR = RAW / "wisconsin"
PARCELS = "https://services3.arcgis.com/n6uYoouQZW75n5WI/ArcGIS/rest/services/Wisconsin_Statewide_Parcels_DB/FeatureServer/0/query"
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_55079_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
STREETS = ["Highway Maintainence and Administration", "Road- Related Facilities", "Solid Waste Collection and Disposal", "Other Sanitation"]
EVERY = ["Parks and Recreation", "Total Debt Service"]
TAXED = ["General Government", "Law Enforcement", "Fire", "Ambulance", "Other Public Safety", "Health and Human Services", "Culture and Education",
         "Conservation and Development", "All Other Expenditures"]
CLASSES = {"1": "houses", "2": "commercial", "3": "industrial", "4": "other", "5": "vacant", "5M": "other", "6": "other", "7": "other"}
LABELS = {"other": "Transport, utilities and other", **M.LABELS, "houses": "Houses and condominiums (in the suburbs, Wisconsin's residential class)",
          "commercial": "Commercial (in the suburbs, apartment buildings of four or more units too)"}
ALIASES = {"STFRANCIS": "SAINTFRANCIS"}



_blocks = None


def BLOCKS():
    global _blocks
    if _blocks is None:
        _blocks = census_blocks("55", ('079',), CRS)
    return _blocks

def key(name: str) -> str:
    n = re.sub(r"^(CITY|VILLAGE|TOWN) OF ", "", str(name).upper().strip())
    n = re.sub(r"[^A-Z]", "", n)
    return ALIASES.get(n, n)


def fetch() -> gpd.GeoDataFrame:
    f = DIR / "milwaukee_suburbs.parquet"
    if f.exists():
        return gpd.read_parquet(f)
    where = "CONAME='MILWAUKEE' AND PLACENAME <> 'CITY OF MILWAUKEE'"
    total = requests.get(PARCELS, timeout=120, params={"where": where, "returnCountOnly": "true", "f": "json"}).json()["count"]

    def get(off):
        for attempt in range(8):
            try:
                r = requests.get(PARCELS, timeout=300, params={"where": where, "outFields": "PARCELID,PLACENAME,CNTASSDVALUE,LNDVALUE,IMPVALUE,ESTFMKVALUE,PROPCLASS,AUXCLASS",
                                                               "outSR": 4326, "f": "geojson", "orderByFields": "OBJECTID", "resultOffset": off, "resultRecordCount": 2000})
                r.raise_for_status()
                got = r.json().get("features")
                if got is None:
                    raise ValueError("no features")
                return got
            except (requests.RequestException, ValueError):
                time.sleep(5 * (attempt + 1))
        raise SystemExit(f"parcels failed at offset {off}")

    with ThreadPoolExecutor(6) as ex:
        feats = [x for got in ex.map(get, range(0, total, 2000)) for x in got]
    g = gpd.GeoDataFrame.from_features(feats, crs=4326)
    DIR.mkdir(parents=True, exist_ok=True)
    g.to_parquet(f)
    return g


def suburbs() -> gpd.GeoDataFrame:
    p = fetch().to_crs(CRS)
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    p["assessed"], p["land"], p["value"] = num("CNTASSDVALUE"), num("LNDVALUE"), num("ESTFMKVALUE")
    p["built"] = num("IMPVALUE") > 0
    exempt = p["AUXCLASS"].astype(str).str.startswith("X") | p["PROPCLASS"].isna()
    p["group"] = p["PROPCLASS"].astype(str).map(CLASSES).fillna("other").where(~exempt, "exempt")
    p["k"] = p["PLACENAME"].map(key)
    p["geokey"] = p.geometry.normalize().to_wkb(hex=True)  # condominium units are stacked copies of their building's outline
    agg = p.groupby("geokey").agg(assessed=("assessed", "sum"), value=("value", "sum"), land=("land", "max"), built=("built", "any"), k=("k", "first"),
                                  group=("group", lambda g: g.mode().iat[0]))
    out = gpd.GeoDataFrame(agg, geometry=p.drop_duplicates("geokey").set_index("geokey").geometry.reindex(agg.index).values, crs=CRS).reset_index(drop=True)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    out["storeys"] = 0.0
    return out[out.geometry.area > 0].reset_index(drop=True)


def roads() -> gpd.GeoDataFrame:
    f = DIR / "tl_roads_milwaukee.zip"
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
    fin = pd.concat([pd.read_excel(DIR / "cmreb2024.xlsx", s).assign(kind=s) for s in ("Cities", "Villages")])
    fin = fin[fin["CountyName"].astype(str).str.upper() == "MILWAUKEE"].copy()
    sub = suburbs()
    rd = roads()
    parts, members = [], []
    for _, m in fin.assign(order=fin["Municipality"] != "MILWAUKEE").sort_values(["order", "Municipality"]).iterrows():
        name = m["Municipality"].title().replace("Saint ", "St. ")
        if m["Municipality"] == "MILWAUKEE":
            p, _ = M.lots()
            p = p.to_crs(CRS)
        else:
            p = sub[sub["k"] == key(m["Municipality"])].reset_index(drop=True).copy()
        tax_total = float(m["General Property Taxes"])
        if p.empty or tax_total <= 0 or p["assessed"].sum() <= 0:
            print(f"  {name}: left out ({len(p)} lots)")
            continue
        p["tax"] = p["assessed"] * tax_total / p["assessed"].sum()
        p.loc[p["tax"] <= 0, "group"] = "exempt"
        p["taxed"] = p["tax"] > 0
        p["served"] = p["taxed"] & p["built"] & (p["group"] != "vacant")
        spend = {"streets": float(m[STREETS].sum()), "every_lot": float(m[EVERY].sum()), "taxed_lot": float(m[TAXED].sum())}
        if "homes" not in p or p["homes"].sum() == 0:  # the City of Milwaukee has its own counts
            p["homes"] = census_homes(p, BLOCKS())  # 2020 census housing units by block (common.census_homes)
        cost, info = spread(p, clip(rd, p), spend)
        k = p["tax"].sum() / cost.sum()
        p["cost"] = cost * k
        p["net"] = p["tax"] - p["cost"]
        p["cls"] = p["group"].map(M.CLASS).fillna("other")
        p = classify(p, other_group="other", homes_by_lot=False)  # subgroups; transport and utilities to other
        p.loc[p["cls"].eq("multi") & (p["storeys"] >= TOWER_STOREYS), "cls"] = "tower"
        code = str(m["CountyCode"]).zfill(2) + str(m["MuniCode"]).zfill(3)  # the Department of Revenue's county and municipal codes
        p["mun"] = code
        groups = groups_table(p, LABELS)
        for r in groups:
            r["class"] = M.CLASS.get(r["key"], "other")
        box = gpd.GeoSeries([p.geometry.union_all().envelope], crs=CRS).to_crs(4326).total_bounds
        members.append({"code": code, "name": name, "tax_total": float(p["tax"].sum()), "lot_ha": float(p.geometry.area.sum() / 1e4), "cost_to_tax": k,
                        "budget": {**info, **spend}, "groups": groups, "box": [round(float(v), 4) for v in box]})
        parts.append(p[[c for c in ["tax", "cost", "net", "value", "land", "cls", "group", "mun", "geometry", "homes", "sub", "f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"] if c in p]])
        houses = next((r for r in groups if r["key"] == "houses"), {})
        print(f"  {name}: {len(p):,} lots, tax ${p['tax'].sum() / 1e6:,.1f}M, spending ${info['total'] / 1e6:,.1f}M "
              f"({info['placed_pct']:.0f}% of street points placed); houses {houses.get('ratio') or 0:.2f}")
    p = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=CRS)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Greater Milwaukee", "country": "United States", "centre": [43.02, -87.95], "year": 2024, "currency": "USD", "heights": True,
            "all_label": f"All {len(members)} municipalities", "members": [{"code": x["code"], "name": x["name"], "box": x["box"]} for x in members]}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = M.CLASS.get(r["key"], "other")
    total = sum(x["budget"]["total"] for x in members)
    summary = {**{k: v for k, v in meta.items() if k != "members"}, "region": True, "members": members, "tax_total": float(p["tax"].sum()),
               "budget": {"total": float(total)}, "cost_to_tax": float(p["tax"].sum() / total), "left_out": 0.0, "lot_ha": float(p.geometry.area.sum() / 1e4),
               "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()), "cells_deficit": int((g.net < 0).sum()),
               "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Greater Milwaukee: {len(members)} municipalities, {len(p):,} lots, tax ${summary['tax_total'] / 1e6:,.0f}M; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")


if __name__ == "__main__":
    build()
