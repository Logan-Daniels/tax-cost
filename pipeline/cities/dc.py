"""Washington, DC: every property's 2026 real property tax from the Office of Tax and Revenue's records (the
Integrated Tax System Public Extract, ITSPE), placed on the Common Ownership Lots (Owner Polygons) by square, suffix
and lot, with condominium units and other records without a polygon of their own shared over the lots of their square,
against the District's FY2027 local-funds budget, spread as in DECISIONS.md. The District is a city and a state at
once; its real property tax is all its own.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.dc
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import classify, stack_agg, merge_stacked, RAW, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "dc", 26985  # NAD83 / Maryland, metres (the District's own projection)
DIR = RAW / SLUG
DCGIS = "https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA"
OWNER = f"{DCGIS}/Property_and_Land_WebMercator/FeatureServer/40"
ITSPE = "https://services.arcgis.com/neT9SoYxizqTHZPH/arcgis/rest/services/ITSPE_08172026/FeatureServer/0"
ROADS = f"{DCGIS}/Transportation_WebMercator/MapServer/162"  # Roadway SubBlock: centrelines, block by block
FIELDS = "SSL,SQUARE,USECODE,PROPTYPE,CLASSTYPE,ANNUALTAX,ASSESSMENT,NEWLAND,NEWIMPR"
# FY2027 Local Budget Act of 2026 (Bill 26-659, the amendment in the nature of a substitute adopted at second reading,
# 23 June 2026; data/raw/dc/lba_fy2027.pdf; where the text shows an amount struck and another inserted, the inserted
# one), local funds, $ millions: $12,242.7 million in all. (FY2026: $12,068.0 million.)
TOTAL, SCHOOLS = 12_242.67, 3_862.08  # the public education system title left out
STREETS = 179.23 + 99.41  # Public Works (collection, street cleaning) and the District Department of Transportation
EVERY_LOT = 74.95 + 1_299.43 + 40.65 + 13.0  # Parks and Recreation; repayment of loans and interest, pay-as-you-go capital, issuance costs
CLASS = {"houses": "houses", "apartments": "multi", "condos": "multi", "commercial": "commercial", "industrial": "industrial",
         "vacant": "vacant", "exempt": "public", "other": "other"}
LABELS = {"houses": "Houses and row houses", "apartments": "Apartment buildings and co-operatives", "condos": "Condominiums",
          "commercial": "Commercial and offices", "industrial": "Industrial", "vacant": "Vacant land",
          "exempt": "Exempt (federal, District, institutional)", "other": "Taxable religious, educational, embassy and other"}


FLOOR_KEYS = ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth")


def arcgis(url: str, fields: str, dest, geometry: bool) -> gpd.GeoDataFrame | pd.DataFrame:
    if not dest.exists():
        feats, off = [], 0
        while True:
            r = requests.get(url + "/query", timeout=300, params={
                "where": "1=1", "outFields": fields, "outSR": 4326, "f": "geojson" if geometry else "json",
                "returnGeometry": str(geometry).lower(), "resultOffset": off, "resultRecordCount": 2000, "orderByFields": "OBJECTID"})
            r.raise_for_status()
            got = r.json().get("features", [])
            feats += got
            if len(got) < 2000:
                break
            off += len(got)
        dest.write_text(json.dumps({"type": "FeatureCollection", "features": feats} if geometry else [f["attributes"] for f in feats]))
    return gpd.read_file(dest) if geometry else pd.read_json(dest)


RULES = [(("Residential-Condominium", "Condominium-"), "condos"),
         (("Residential-Multi", "Residential-Apartment", "Residential-Cooperative", "Garage-Multifamily"), "apartments"),
         (("Residential-",), "houses"),
         (("Commercial-", "Store-", "Hotel", "Restaurant", "Office-", "Parking"), "commercial"),
         (("Industrial-",), "industrial"), (("Vacant-",), "vacant")]


def group(proptype: str) -> str:
    p = str(proptype or "")
    for prefixes, g in RULES:
        if p.startswith(prefixes):
            return g
    return "other"


def lots() -> tuple[gpd.GeoDataFrame, dict]:
    owner = arcgis(OWNER, "SSL,SQUARE,CONDOLOT,UNDERLIES_CONDO", DIR / "owner_polygons.geojson", True).to_crs(CRS)
    owner["geometry"] = owner.geometry.make_valid().buffer(0)
    owner = owner[owner.geometry.area > 0].reset_index(drop=True)
    owner["ssl"] = owner["SSL"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    t = arcgis(ITSPE, FIELDS, DIR / "itspe.json", False)
    t["ssl"] = t["SSL"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    # a negative annual tax (98 records, -$98,694 in all, mostly vacant lots) is a credit or refund carried on the roll, not tax levied
    t["tax"] = pd.to_numeric(t["ANNUALTAX"], errors="coerce").fillna(0).clip(lower=0)
    t["value"] = pd.to_numeric(t["ASSESSMENT"], errors="coerce").fillna(0)
    t["land"] = pd.to_numeric(t["NEWLAND"], errors="coerce").fillna(0)
    t["built"] = pd.to_numeric(t["NEWIMPR"], errors="coerce").fillna(0) > 0
    t["group"] = t["PROPTYPE"].map(group)
    t["desc"] = t["PROPTYPE"].fillna("").astype(str)
    t["tall"] = pd.to_numeric(t["USECODE"], errors="coerce").isin([22, 17, 117, 217])  # elevator apartments and vertical condominiums (the codes are numbers)
    # density from the assessor's appraisal records (CAMA): dwelling units (houses' units, one per condominium unit, and
    # apartment buildings' units; hotel rooms and office suites in the commercial file left out) and gross building area
    cama = "https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/Property_and_Land_WebMercator/FeatureServer/{}"
    res = arcgis(cama.format(25), "SSL,NUM_UNITS,GBA", DIR / "cama_residential.json", False)
    con = arcgis(cama.format(24), "SSL,LIVING_GBA", DIR / "cama_condominium.json", False)
    com = arcgis(cama.format(23), "SSL,NUM_UNITS,LIVING_GBA", DIR / "cama_commercial.json", False)
    key = lambda d: d["SSL"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()  # noqa: E731
    n = lambda d, c: pd.to_numeric(d[c], errors="coerce").fillna(0)  # noqa: E731
    homes = pd.concat([n(res, "NUM_UNITS").groupby(key(res)).sum(), pd.Series(1.0, index=key(con)).groupby(level=0).sum()]).groupby(level=0).sum()
    com_units = n(com, "NUM_UNITS").groupby(key(com)).sum()
    floor = pd.concat([n(res, "GBA").groupby(key(res)).sum(), n(con, "LIVING_GBA").groupby(key(con)).sum(),
                       n(com, "LIVING_GBA").groupby(key(com)).sum()]).groupby(level=0).sum() * 0.092903
    t["homes"] = t["ssl"].map(homes).fillna(0) + t["ssl"].map(com_units).fillna(0).where(t["group"].isin(["apartments", "condos", "houses"]), 0.0)
    t["floor"] = t["ssl"].map(floor).fillna(0)
    # floor space by use (common.FLOOR_USES): houses' and condominium units' areas as homes; commercial buildings section
    # by section by their use codes (the commercial file again, with USECODE; DC's use code table in words)
    com_use = arcgis(cama.format(23), "SSL,LIVING_GBA,USECODE", DIR / "cama_commercial_use.json", False)
    codes = {x["attributes"]["CODE"].strip(): x["attributes"]["DESCRIPTION"].upper() for x in json.load(open(DIR / "use_codes.json"))["features"]}
    desc_of = pd.to_numeric(com_use["USECODE"], errors="coerce").fillna(-1).astype(int).map(lambda c: codes.get(f"{c:03d}", ""))
    has = lambda pat: desc_of.str.contains(pat, regex=True)  # noqa: E731
    cat = np.select([has("GARAGE|PARKING"), has("MIXED USE"), has("RESIDENTIAL|MULTI-FAMILY|APARTMENT|CONDO|COOP|FLATS"), has("OFFICE"),
                     has("HOTEL|MOTEL|INN|TRANSIENT"), has("INDUSTRIAL|WAREHOUSE"), has("STORE|RETAIL|RESTAURANT|SHOPPING|SERVICE STATION|BANK|MARKET")],
                    ["f_par", "mixed", "f_res", "f_off", "f_hot", "f_ind", "f_ret"], "f_oth")
    a = n(com_use, "LIVING_GBA")
    sec = pd.DataFrame({"ssl": key(com_use), **{k: np.where(cat == k, a, 0.0) for k in FLOOR_KEYS}})
    sec["f_res"] += np.where(cat == "mixed", a / 2, 0.0)
    sec["f_ret"] += np.where(cat == "mixed", a / 2, 0.0)
    fu = pd.concat([pd.DataFrame({"ssl": key(res), "f_res": n(res, "GBA")}), pd.DataFrame({"ssl": key(con), "f_res": n(con, "LIVING_GBA")}), sec],
                   ignore_index=True).fillna(0.0).groupby("ssl")[list(FLOOR_KEYS)].sum()
    for k in FLOOR_KEYS:
        t[k] = t["ssl"].map(fu[k]).fillna(0.0)
    direct = t[t["ssl"].isin(set(owner["ssl"]))]
    rest = t[~t["ssl"].isin(set(owner["ssl"]))]
    by = direct.groupby("ssl").agg(desc=("desc", "first"), tax=("tax", "sum"), value=("value", "sum"), land=("land", "sum"), built=("built", "any"), tall=("tall", "any"),
                                   homes=("homes", "sum"), floor=("floor", "sum"), group=("group", "first"), **{k: (k, "sum") for k in FLOOR_KEYS})
    p = owner.merge(by, left_on="ssl", right_index=True, how="left").fillna({"tax": 0.0, "value": 0.0, "land": 0.0, "homes": 0.0, "floor": 0.0, **{k: 0.0 for k in FLOOR_KEYS},
                                                                              "built": False, "tall": False, "group": "other"})
    # records without a polygon (condominium units above all) go to their square's condominium lots, or failing that,
    # to all its lots, by area
    p["area"] = p.geometry.area
    condo = p["CONDOLOT"].astype(str).eq("Y") | p["UNDERLIES_CONDO"].astype(str).isin(["Y", "1", "True"])
    placed = 0.0
    for sq, recs in rest.groupby("SQUARE"):
        mine = p.index[(p["SQUARE"] == sq) & condo]
        if not len(mine):
            mine = p.index[p["SQUARE"] == sq]
        if not len(mine):
            continue
        w = p.loc[mine, "area"] / p.loc[mine, "area"].sum()
        for col in ("tax", "value", "land", "homes", "floor", *FLOOR_KEYS):
            p.loc[mine, col] += w * recs[col].sum()
        p.loc[mine, "built"] |= bool(recs["built"].any())
        if recs["tax"].sum() > 0 and recs.loc[recs["tall"], "tax"].sum() > recs["tax"].sum() / 2:  # mostly vertical condominium units
            p.loc[mine, "tall"] = True
        if recs["group"].eq("condos").any():
            p.loc[mine, "group"] = "condos"
        placed += recs["tax"].sum()
    p, folded = merge_stacked(p, stack_agg(p), order="tax")  # air-rights and other parcels drawn over the same land (north of Union Station)
    p.loc[p["tax"] <= 0, "group"] = "exempt"
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & (p["group"] != "vacant")
    info = {"stacked_merged": int(folded), "records": int(len(t)), "direct": int(len(direct)), "by_square_tax": float(placed), "tax_records": float(t["tax"].sum()),
            "placed_pct": float((direct["tax"].sum() + placed) / t["tax"].sum() * 100), "polygons": int(len(p))}
    return p.drop(columns=["area"]), info


def build() -> None:
    p, roll = lots()
    roads = arcgis(ROADS, "*", DIR / "roads.geojson", True).to_crs(CRS)
    spend = {"streets": STREETS * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TOTAL - SCHOOLS - STREETS - EVERY_LOT) * 1e6}
    cost, info = spread(p, roads.geometry, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
    p.loc[p["cls"].eq("multi") & p["tall"].astype(bool), "cls"] = "tower"  # the map's mid- and high-rise apartments
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Washington", "country": "United States", "centre": [38.9072, -77.0369], "year": 2026, "currency": "USD", "heights": bool((g["u"] == "r").any() or (g["ut"] == "r").any())}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": SCHOOLS * 1e6,
               "left_out_note": "the public education systems", "roll": roll,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"DC: {roll['records']:,} tax records, {roll['direct']:,} on their own lot, the rest shared over their square; "
          f"{roll['placed_pct']:.1f}% of the ${roll['tax_records'] / 1e6:,.0f}M placed; {len(p):,} lots; budget spread ${info['total'] / 1e6:,.0f}M "
          f"(streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
