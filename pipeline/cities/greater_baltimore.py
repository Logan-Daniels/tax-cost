"""Greater Baltimore on one map: Baltimore City and the counties of Anne Arundel, Baltimore, Carroll, Harford, Howard
and Queen Anne's, each with its own fiscal 2024 property tax and operating spending from the Department of
Legislative Services' Local Government Finances in Maryland (md_lgf.py), spread over its own lots and streets and
scaled to its own tax, so each still adds up to zero. Maryland's counties provide most local services themselves, so
each is a member, as London's boroughs are; the few towns inside them, with their own small levies, aren't modelled.

Lots: Baltimore City's from baltimore.py (its parcel outlines and City tax bills, scaled to its fiscal 2024 property
tax); the counties' from the State Department of Assessments and Taxation's parcel points (md_fetch.py), each drawn
as a square of its own land area, as for Edmonton, condominium units stacked on one point summed together; each
county's tax by full market value (one county rate). Groups from SDAT's land use code (as baltimore.py), condominiums
(U) and agricultural land (A) apart. Streets: the Census Bureau's TIGER/Line 2025 roads for the seven jurisdictions (2024 for Baltimore County, whose 2025 file the Census server refused).

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.md_lgf     # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.md_fetch   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.greater_baltimore
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely

from ..common import classify, fold_point_copies, RAW, TOWER_STOREYS, WEB, grid, groups_table, spread, write_grid, write_json, fill_land
from . import baltimore as BC

SLUG, CRS = "greater-baltimore", BC.CRS
DIR = RAW / "maryland"
MEMBERS = {"BACI": "Baltimore City", "ANNE": "Anne Arundel", "BACO": "Baltimore County", "CARR": "Carroll", "HARF": "Harford", "HOWA": "Howard",
           "QUEE": "Queen Anne's"}
FIPS = ["24510", "24003", "24005", "24013", "24025", "24027", "24035"]
# every Maryland jurisdiction's SDAT code to its Census code: Greater Washington's Maryland counties come through here too
MD_FIPS = {"ALLE": "24001", "ANNE": "24003", "BACO": "24005", "CALV": "24009", "CARO": "24011", "CARR": "24013", "CECI": "24015", "CHAR": "24017",
           "DORC": "24019", "FRED": "24021", "GARR": "24023", "HARF": "24025", "HOWA": "24027", "KENT": "24029", "MONT": "24031", "PRIN": "24033",
           "QUEE": "24035", "STMA": "24037", "SOME": "24039", "TALB": "24041", "WASH": "24043", "WICO": "24045", "WORC": "24047", "BACI": "24510"}
KEEP = {"S1200", "S1400", "S1730"}
GROUPS = {**BC.GROUPS, "U": "condos", "A": "farm", "CA": "other", "MA": "other", "TH": "houses"}
LABELS = {"other": "Transport, utilities and other", **BC.LABELS, "houses": "Houses and townhouses", "farm": "Agricultural"}
CLASS = {"other": "other", **BC.CLASS, "farm": "other"}


def county_land(code: str):
    """The county's land: the Census Bureau's cartographic boundary (1:500,000, clipped at the shoreline, so the
    Chesapeake and the tidal rivers are left out), for filling in the land of parcels larger than their squares."""
    f = RAW / "census" / "cb_2023_us_county_500k.zip"
    if not f.exists():
        return None
    fips = MD_FIPS[code]
    c = gpd.read_file(f"zip://{f}", where=f"GEOID = '{fips}'").to_crs(CRS)
    return shapely.union_all(c.geometry.values) if len(c) else None


def county_lots(code: str) -> gpd.GeoDataFrame:
    g = gpd.read_parquet(DIR / "points" / f"{code}.parquet").to_crs(CRS)
    num = lambda c: pd.to_numeric(g[c], errors="coerce").fillna(0)  # noqa: E731
    g["value"], g["land"], g["built"] = num("NFMTTLVL"), num("NFMLNDVL"), num("NFMIMPVL") > 0
    sqft = g["LUOM"].astype(str).str.upper().eq("S")
    g["area"] = np.where(sqft, num("LANDAREA") * 0.092903, num("LANDAREA") * 4046.86)
    g.loc[g["area"] <= 0, "area"] = num("ACRES") * 4046.86
    g["storeys"] = num("BLDG_STORY")
    g["group"] = g["LU"].astype(str).str.strip().map(GROUPS).fillna("other")
    g.loc[(g["group"] != "exempt") & ~g["built"] & (g["value"] > 0), "group"] = "vacant"
    # homes: SDAT's BLDG_UNITS; a built house or condominium account without it is one home, and an apartment
    # building without it (15-22% of them in Anne Arundel and Baltimore County) takes the county's median apartment
    # building; mixed commercial-residential properties count only the units they record
    lu = g["LU"].astype(str).str.strip()
    units = num("BLDG_UNITS")
    apt_median = float(units[(lu == "M") & (units > 0)].median()) if ((lu == "M") & (units > 0)).any() else 0.0
    g["homes"] = np.select([lu.isin(["R", "TH", "U"]), lu.eq("M"), lu.isin(["CR", "RC"])],  # TH: townhouses, a code of their own
                           [np.where(units > 0, units, g["built"].astype(float)), np.where(units > 0, units, apt_median), units], 0.0)
    g["key"] = g.geometry.to_wkb(hex=True)  # condominium units share their building's point
    n = g.groupby("key")["ACCTID"].transform("size")
    g.loc[(n > 1) & g["group"].eq("houses"), "group"] = "condos"
    agg = g.groupby("key").agg(value=("value", "sum"), land=("land", "max"), built=("built", "any"), area=("area", "max"), storeys=("storeys", "max"),
                               homes=("homes", "sum"),
                               group=("group", lambda s: "condos" if (s == "condos").any() else s.mode().iat[0]))
    pts = g.drop_duplicates("key").set_index("key").geometry.reindex(agg.index)
    copies = fold_point_copies(pts, agg["area"])  # a complex's buildings each carrying the whole complex's land at points of their own
    agg.loc[copies, "area"] = 0.0
    if copies:
        print(f"  {code}: {len(copies):,} points' copied land counted once")
    side = np.sqrt(agg["area"].clip(lower=50, upper=400 * 400).values)  # each parcel a square of its land area, 50 m² to 16 ha
    geom = np.array([pt.buffer(s / 2, cap_style="square") for pt, s in zip(pts.values, side)], dtype=object)
    # a parcel larger than 16 ha (farms, woods) keeps its square and takes the rest of its land from the free hectares nearest its point
    px, py = np.array([pt.x for pt in pts.values]), np.array([pt.y for pt in pts.values])
    geom, fill = fill_land(geom, px, py, agg["area"].to_numpy(dtype=float), county_land(code), cap=400 * 400)
    print(f"  {code}: {fill['units']:,} parcels over 16 ha took {fill['placed_ha']:,.0f} of the {fill['wanted_ha']:,.0f} ha their squares left out")
    out = gpd.GeoDataFrame(agg.reset_index(drop=True), geometry=geom, crs=CRS)
    out.loc[out["group"].eq("exempt"), "value"] = 0.0
    return out


def roads() -> gpd.GeoDataFrame:
    parts = []
    for c in FIPS:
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
    fin = json.loads((DIR / "lgf_summary_2024.json").read_text())
    rd = roads()
    parts, members = [], []
    for code, name in MEMBERS.items():
        c = fin[name]
        if code == "BACI":
            p, _ = BC.lots()
            p = p.to_crs(CRS).copy()
            p["storeys"] = 0.0
            base = p["tax"]
        else:
            p = county_lots(code)
            base = p["value"]
        p["tax"] = base * c["property_tax"] / base.sum()
        p.loc[p["tax"] <= 0, "group"] = "exempt"
        p["taxed"] = p["tax"] > 0
        p["served"] = p["taxed"] & p["built"].astype(bool) & (p["group"] != "vacant")
        spend = {w: max(c[w], 0.0) for w in ("streets", "every_lot", "taxed_lot")}
        cost, info = spread(p, clip(rd, p), spend)
        k = p["tax"].sum() / cost.sum()
        p["cost"] = cost * k
        p["net"] = p["tax"] - p["cost"]
        p["cls"] = p["group"].map(CLASS).fillna("other")
        p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
        p.loc[p["cls"].eq("multi") & (p["storeys"] >= TOWER_STOREYS), "cls"] = "tower"
        p["mun"] = code
        groups = groups_table(p, LABELS)
        for x in groups:
            x["class"] = CLASS.get(x["key"], "other")
        box = gpd.GeoSeries([p.geometry.union_all().envelope], crs=CRS).to_crs(4326).total_bounds
        members.append({"code": code, "name": name, "tax_total": float(p["tax"].sum()), "lot_ha": float(p.geometry.area.sum() / 1e4), "cost_to_tax": k,
                        "budget": {**info, **spend}, "groups": groups, "box": [round(float(v), 4) for v in box]})
        parts.append(p[[c for c in ["tax", "cost", "net", "value", "land", "cls", "group", "mun", "geometry", "homes", "sub", "f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"] if c in p]])
        houses = next((x for x in groups if x["key"] == "houses"), {})
        print(f"  {name}: {len(p):,} lots, tax ${p['tax'].sum() / 1e6:,.1f}M, spending ${info['total'] / 1e6:,.1f}M "
              f"({info['placed_pct']:.0f}% of street points placed); houses {houses.get('ratio') or 0:.2f}", flush=True)
    p = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=CRS)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Greater Baltimore", "country": "United States", "centre": [39.29, -76.61], "year": 2024, "currency": "USD", "heights": True,
            "all_label": "All seven", "member_noun": "City or county", "members": [{"code": x["code"], "name": x["name"], "box": x["box"]} for x in members]}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for x in groups:
        x["class"] = CLASS.get(x["key"], "other")
    total = sum(x["budget"]["total"] for x in members)
    summary = {**{k: v for k, v in meta.items() if k != "members"}, "region": True, "members": members, "tax_total": float(p["tax"].sum()),
               "budget": {"total": float(total)}, "cost_to_tax": float(p["tax"].sum() / total), "left_out": 0.0, "lot_ha": float(p.geometry.area.sum() / 1e4),
               "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()), "cells_deficit": int((g.net < 0).sum()),
               "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Greater Baltimore: {len(members)} members, {len(p):,} lots, tax ${summary['tax_total'] / 1e6:,.0f}M; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")


if __name__ == "__main__":
    build()
