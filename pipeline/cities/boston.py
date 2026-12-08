"""Boston: every parcel's FY2026 property tax from the City's assessment data (Massachusetts property tax is wholly the
City's), joined to the City's 2025 parcels, against the City's FY2026 operating budget, spread as in DECISIONS.md.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.boston
"""
from __future__ import annotations

import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd

from ..common import classify, census_blocks, census_homes, TOWER_STOREYS, RAW, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "boston", 26986  # NAD83 / Massachusetts Mainland, metres
DIR = RAW / SLUG
ASSESS = DIR / "fy2026-property-assessment-data_rev.csv"
PARCELS = DIR / "parcels_2025_geojson.zip"
BUDGET = DIR / "fy27-adopted-operating-open-data.csv"
STREETS = DIR / "boston_street_segments.geojson"
YEAR_COL = "FY26 Appropriation"  # the budget year the FY2026 tax pays for
GROUPS = {"R1": "houses", "R2": "houses", "R3": "houses", "R4": "apartments", "A": "apartments", "CM": "condos", "CD": "condos",
          "CP": "condos", "RC": "mixed", "C": "commercial", "CC": "commercial", "CL": "land", "RL": "land", "I": "industrial",
          "E": "exempt", "EA": "exempt"}
LABELS = {"houses": "One- to three-family houses", "apartments": "Apartment buildings (four or more units)", "condos": "Condominiums",
          "mixed": "Mixed residential and commercial", "commercial": "Commercial", "industrial": "Industrial", "land": "Vacant land",
          "exempt": "Exempt (public, institutional, nonprofit)", "other": "Other"}
CLASS = {"houses": "houses", "apartments": "multi", "condos": "multi", "mixed": "commercial", "commercial": "commercial",
         "industrial": "industrial", "exempt": "public", "land": "vacant", "other": "other"}  # for comparing cities
num = lambda s: pd.to_numeric(s.astype(str).str.replace(r"[\$,\s]", "", regex=True), errors="coerce").fillna(0)  # noqa: E731



_blocks = None


def BLOCKS():
    global _blocks
    if _blocks is None:
        _blocks = census_blocks("25", ('025',), CRS)
    return _blocks

def lots() -> gpd.GeoDataFrame:
    a = pd.read_csv(ASSESS, dtype=str, low_memory=False, encoding="utf-8-sig")
    a.columns = [c.strip() for c in a.columns]
    a["tax"], a["land"], a["value"] = num(a["GROSS_TAX"]), num(a["LAND_VALUE"]), num(a["TOTAL_VALUE"])
    a["gid"] = a["GIS_ID"].astype(str).str.strip()
    # density: floor area only (GROSS_AREA, square feet to m²). The file's dwelling counts (RES_UNITS) are kept for
    # condominium buildings alone, not houses or apartment buildings, so there is no homes view for Boston. A
    # condominium's area is on its units' records; in a few buildings every unit carries the whole building's area,
    # which then counts once.
    a["floor"] = num(a["GROSS_AREA"]) * 0.092903
    cd = a["LU"].astype(str).str.split(" - ").str[0].str.strip().eq("CD")
    same = a[cd].groupby("GIS_ID")["floor"].transform(lambda v: len(v) > 1 and v.nunique() == 1)
    repeat = pd.Series(False, index=a.index)
    repeat[same.index] = same.astype(bool) & a.loc[same.index].duplicated("GIS_ID")
    a.loc[repeat, "floor"] = 0.0
    # condominium parking spaces (CP) each carry their garage's whole area: count it once per building
    cp = a["LU"].astype(str).str.split(" - ").str[0].str.strip().eq("CP")
    a.loc[cp & a[cp].duplicated("GIS_ID").reindex(a.index, fill_value=False), "floor"] = 0.0
    a["lu"] = a["LU"].astype(str).str.split(" - ").str[0].str.strip()
    a["desc"] = a["LU_DESC"].fillna("").astype(str) + " | " + a["BLDG_TYPE"].fillna("").astype(str)
    # floor space by use (common.FLOOR_USES), record by record: condominium units have records of their own (a condo main
    # record covers the whole building again, so its area is left out); a residential and commercial building's floor is
    # shared by its dwelling and commercial unit counts (the roll gives no floor split)
    lu, dd = a["lu"], a["LU_DESC"].fillna("").str.upper()
    fl = a["floor"].where(lu.ne("CM"), 0.0)
    res_u = pd.to_numeric(a["RES_UNITS"], errors="coerce").fillna(0)
    com_u = pd.to_numeric(a["COM_UNITS"], errors="coerce").fillna(0)
    share = np.where((res_u + com_u) > 0, res_u / (res_u + com_u).clip(lower=1), 0.5)
    cat = np.select([lu.isin(["R1", "R2", "R3", "R4", "A", "CD"]), lu.eq("CP") | dd.str.contains("PARKING"), lu.eq("I") | dd.str.contains("INDUSTR|WHSE|WAREHOUSE|STORAGE"),
                     dd.str.contains("OFFICE"), dd.str.contains("HOTEL|MOTEL"), dd.str.contains("RETAIL|STORE|RESTAURANT|RET/|STRIP|SHOP|BANK|SERVICE|GARAGE|CAFE")],
                    ["f_res", "f_par", "f_ind", "f_off", "f_hot", "f_ret"], "f_oth")
    mixed = lu.eq("RC")
    for k in ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"):
        a[k] = np.where(cat == k, fl, 0.0)
    a["f_res"] = np.where(mixed, fl * share, a["f_res"])
    a["f_ret"] = np.where(mixed, fl * (1 - share), a["f_ret"])
    a["f_oth"] = np.where(mixed, 0.0, a["f_oth"])
    # a building's storeys: the houses' floors, or the highest floor any of its condominium units is on
    a["storeys"] = pd.concat([pd.to_numeric(a["RES_FLOOR"], errors="coerce"), pd.to_numeric(a["CD_FLOOR"], errors="coerce")], axis=1).max(axis=1)
    lu = a.groupby("gid")["lu"].agg(lambda s: "CM" if s.isin(["CM", "CD", "CP"]).any() else s.mode().iat[0])
    by = a.groupby("gid")[["tax", "land", "value", "floor", "f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"]].sum().assign(lu=lu, storeys=a.groupby("gid")["storeys"].max(),
                                                                    desc=a.sort_values("value", ascending=False).groupby("gid")["desc"].first())
    z = zipfile.ZipFile(PARCELS)
    p = gpd.read_file(f"zip://{PARCELS}!{next(n for n in z.namelist() if n.endswith('.geojson'))}").to_crs(CRS)
    p["gid"] = p["MAP_PAR_ID"].astype(str).str.strip()
    p["geometry"] = p.geometry.make_valid().buffer(0)  # some polygons cross themselves
    p = p.dissolve(by="gid").reset_index()[["gid", "geometry"]]  # a few parcels come in pieces
    p = p.merge(by, left_on="gid", right_index=True, how="left").fillna({"tax": 0, "land": 0, "value": 0, "floor": 0, "lu": "", "storeys": 0, "desc": "", **{k: 0.0 for k in ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth")}})
    p["group"] = p["lu"].map(GROUPS).fillna("other")
    p.loc[(p["tax"] <= 0) & (p["group"] != "exempt"), "group"] = "exempt"  # untaxed land, whatever its use
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & (p["value"] - p["land"] > 0)  # with a building
    p["geometry"] = p.geometry.buffer(0)
    matched = by["tax"][by.index.isin(set(p["gid"]))].sum() / by["tax"].sum() * 100
    return p[p.geometry.area > 0].reset_index(drop=True), matched, float(by["tax"].sum())


def budget() -> tuple[dict[str, float], pd.DataFrame]:
    b = pd.read_csv(BUDGET)
    b = b[b["Cabinet"].notna()].copy()  # the file ends with a grand total row
    b["amount"] = num(b[YEAR_COL])
    way = pd.Series("taxed_lot", index=b.index)
    way[b["Cabinet"].eq("Streets Cabinet")] = "streets"
    way[b["Dept"].str.contains("Parks", case=False, na=False) | b["Dept"].eq("Debt Service")] = "every_lot"
    way[b["Cabinet"].eq("Education Cabinet") | b["Dept"].eq("Charter School Tuition")] = "left out (schools)"
    b["way"] = way
    t = b.groupby("way")["amount"].sum()
    return {w: float(t.get(w, 0)) for w in ("streets", "every_lot", "taxed_lot")}, b


def build() -> None:
    p, matched, tax_total = lots()
    spend, b = budget()
    streets = gpd.read_file(STREETS).to_crs(CRS)
    streets = streets[~streets["CFCC"].astype(str).str.startswith(("A1", "A6"))]  # leave out the state's limited-access highways and ramps
    p["homes"] = census_homes(p, BLOCKS())  # 2020 census housing units by block (common.census_homes)
    cost, info = spread(p, streets.geometry, spend)
    k = p["tax"].sum() / cost.sum()  # costs in tax terms, so the balance adds up to zero
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=False)  # subgroups; transport and utilities to other
    p.loc[p["cls"].eq("multi") & (p["storeys"].fillna(0) >= TOWER_STOREYS), "cls"] = "tower"  # the map's mid- and high-rise apartments
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Boston", "country": "United States", "centre": [42.3601, -71.0589], "year": 2026, "currency": "USD", "heights": bool((g["u"] == "r").any() or (g["ut"] == "r").any())}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {
        **meta, "tax_total": float(p["tax"].sum()), "tax_matched_pct": matched, "budget": info, "cost_to_tax": k,
        "left_out": float(b.loc[b["way"].str.startswith("left out"), "amount"].sum()),
        "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)),
        "cells_surplus": int((g.net > 0).sum()), "cells_deficit": int((g.net < 0).sum()),
        "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups,
    }
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Boston: {len(p):,} lots, tax ${p['tax'].sum() / 1e6:,.0f}M ({matched:.2f}% of the ${tax_total / 1e6:,.0f}M matched); "
          f"budget spread ${info['total'] / 1e6:,.0f}M (streets ${spend['streets'] / 1e6:,.0f}M on {info['street_km']:,.0f} km, "
          f"{info['placed_pct']:.1f}% placed; every lot ${spend['every_lot'] / 1e6:,.0f}M; taxed lots ${spend['taxed_lot'] / 1e6:,.0f}M), "
          f"left out ${summary['left_out'] / 1e6:,.0f}M; cost to tax {k:.3f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
