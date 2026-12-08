"""Dallas: every parcel's City of Dallas property tax for tax year 2026 (FY2026-27) against the City's FY2026-27 General
Fund and general obligation debt service, spread as in DECISIONS.md.

Dallas Central Appraisal District's 2026 certified roll (its data products, with supplemental changes) gives each
account's City taxable value after its exemptions (ACCOUNT_APPRL_YEAR, CITY_TAXABLE_VAL), so each account's tax is that
value times 0.6978% (50.75 cents for the General Fund, 19.03 for debt service; adopted September 16, 2026). The City
sets no tax ceiling for older homeowners (no account has one). Business personal property is left out, as for the
other Texas cities. The City's parts in Collin, Denton, Kaufman and Rockwall counties (about a tenth of its taxable
value) are on other districts' rolls and are left out here.

Costs: the FY2026-27 appropriation ordinance (passed September 16, 2026): the General Fund ($2,043.6M) and the General
Obligation Debt Service Fund ($525.4M). Transportation and Public Works along the streets; parks and debt service over
every lot; the rest over taxed lots with buildings. Sanitation, stormwater drainage, aviation and water are their own
funds, outside the General Fund.

Lots: DCAD's 2026 parcels, joined by GIS parcel id; condominium units share their building's parcel and are summed onto
it. Homes: one per house, condominium or townhouse account, two per duplex, and apartments by the units DCAD records on
their buildings.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.dallas
"""
from __future__ import annotations

import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import RAW, WEB, classify, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "dallas", 32614  # WGS 84 / UTM zone 14N
DIR = RAW / SLUG
ROLL = DIR / "DCAD2026_CURRENT.ZIP"
RATE = 0.6978 / 100
GF, DEBT = 2_043_558_000, 525_445_418
STREETS, PARKS = 159_475_119, 119_332_356  # Transportation and Public Works; Park and Recreation
TOTAL, EVERY_LOT = GF + DEBT, PARKS + DEBT
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_48113_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
LABELS = {"houses": "Houses", "condos": "Condominiums and townhouses", "plexes": "Duplexes to fourplexes", "apartments": "Apartment buildings",
          "commercial": "Commercial", "industrial": "Industrial", "exempt": "Exempt and public land", "vacant": "Vacant land",
          "farm": "Farms and ranches", "other": "Transport, utilities and other"}
CLASS = {"houses": "houses", "condos": "multi", "plexes": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial",
         "exempt": "public", "vacant": "vacant", "farm": "other", "other": "other"}
FLOOR_KEYS = ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth")


def group_of(sc: str, res_class: str) -> str:
    sc, rc = str(sc).strip().upper(), str(res_class).upper()
    if sc[:2] in ("A1", "A2", "M3", "O2"):
        return "condos" if ("CONDO" in rc or "TOWN" in rc) else "plexes" if ("DUPLEX" in rc or "TRIPLEX" in rc or "FOURPLEX" in rc) else "houses"
    if sc[:2] == "B1":
        return "apartments"
    if sc[:2] in ("B2", "B3", "B4"):
        return "plexes"
    if sc[:2] in ("C1", "C2", "C3", "O1"):
        return "vacant"
    if sc[:1] in ("D", "E"):
        return "farm"
    if sc[:2] == "F1":
        return "commercial"
    if sc[:2] == "F2":
        return "industrial"
    if sc[:1] == "X":
        return "exempt"
    return "other"  # J (utilities, railroads), G (minerals)


def accounts() -> pd.DataFrame:
    z = zipfile.ZipFile(ROLL)
    a = pd.read_csv(z.open("ACCOUNT_APPRL_YEAR.CSV"), dtype=str, usecols=["ACCOUNT_NUM", "CITY_JURIS_DESC", "CITY_TAXABLE_VAL", "IMPR_VAL", "LAND_VAL", "TOT_VAL",
                                                                         "GIS_PARCEL_ID", "DIVISION_CD", "SPTD_CODE"])
    a = a[a["CITY_JURIS_DESC"].fillna("").str.strip().str.upper().eq("DALLAS") & a["DIVISION_CD"].fillna("").str.strip().ne("BPP")].copy()
    for c in ("CITY_TAXABLE_VAL", "IMPR_VAL", "LAND_VAL", "TOT_VAL"):
        a[c] = pd.to_numeric(a[c], errors="coerce").fillna(0.0)
    a["acct"] = a["ACCOUNT_NUM"].str.strip()
    a["parcel"] = a["GIS_PARCEL_ID"].fillna("").str.strip()
    a["tax"] = a["CITY_TAXABLE_VAL"] * RATE
    res = pd.read_csv(z.open("RES_DETAIL.CSV"), dtype=str, usecols=["ACCOUNT_NUM", "BLDG_CLASS_DESC", "TOT_LIVING_AREA_SF"])
    res["acct"] = res["ACCOUNT_NUM"].str.strip()
    res["area"] = pd.to_numeric(res["TOT_LIVING_AREA_SF"], errors="coerce").fillna(0.0)
    res_class = res.sort_values("area", ascending=False).drop_duplicates("acct").set_index("acct")["BLDG_CLASS_DESC"].fillna("")
    res_area = res.groupby("acct")["area"].sum()
    com = pd.read_csv(z.open("COM_DETAIL.CSV"), dtype=str, usecols=["ACCOUNT_NUM", "BLDG_CLASS_DESC", "GROSS_BLDG_AREA", "NUM_UNITS"])
    com["acct"] = com["ACCOUNT_NUM"].str.strip()
    com["area"] = pd.to_numeric(com["GROSS_BLDG_AREA"], errors="coerce").fillna(0.0)
    com["units"] = pd.to_numeric(com["NUM_UNITS"], errors="coerce").fillna(0.0)
    com_class = com.sort_values("area", ascending=False).drop_duplicates("acct").set_index("acct")["BLDG_CLASS_DESC"].fillna("")
    com_area, com_units = com.groupby("acct")["area"].sum(), com.groupby("acct")["units"].sum()
    rc = a["acct"].map(res_class).fillna("")
    a["group"] = [group_of(s, r) for s, r in zip(a["SPTD_CODE"], rc)]
    a.loc[(a["CITY_TAXABLE_VAL"] <= 0) & ~a["group"].isin(["farm", "other"]), "group"] = "exempt"  # a vacant lot paying nothing is public or charitable land
    sc = a["SPTD_CODE"].fillna("").str.strip().str.upper()
    a["desc"] = (a["acct"].map(com_class).fillna("") + " | " + rc).str.strip(" |")
    a.loc[sc.str.startswith("J5"), "desc"] += " | railroad"
    a.loc[sc.str.startswith("J") & ~sc.str.startswith("J5"), "desc"] += " | utility"
    units = a["acct"].map(com_units).fillna(0.0)
    area_c = a["acct"].map(com_area).fillna(0.0)
    a["homes"] = np.select([a["group"].isin(["houses", "condos"]), a["group"].eq("plexes"), a["group"].eq("apartments")],
                           [1.0, 2.0, np.where(units > 0, units, np.maximum(5.0, (area_c * 0.85 / 900).round()))], 0.0)
    a.attrs["apartments_from_area"] = int((a["group"].eq("apartments") & (units <= 0)).sum())
    # floor space by use (common.FLOOR_USES): living area for homes, gross building area by commercial class otherwise
    d = a["desc"].str.lower()
    cat = np.select([a["group"].isin(["houses", "condos", "plexes", "apartments"]), d.str.contains("office"), d.str.contains("hotel|motel"),
                     d.str.contains("warehouse|storage|industrial|manufactur|plant") | a["group"].eq("industrial"), d.str.contains("parking|garage"),
                     d.str.contains("retail|store|shop|restaurant|service|bank|auto|food|market|center|mall")],
                    ["f_res", "f_off", "f_hot", "f_ind", "f_par", "f_ret"], "f_oth")
    floor = np.where(cat == "f_res", a["acct"].map(res_area).fillna(0.0) + np.where(a["group"].eq("apartments"), area_c, 0.0), area_c)
    for k in FLOOR_KEYS:
        a[k] = np.where(cat == k, floor, 0.0)
    a["floor_sf"] = floor
    return a


def lots() -> gpd.GeoDataFrame:
    a = accounts()
    z = zipfile.ZipFile(DIR / "PARCEL2026.zip")
    shp = next(n for n in z.namelist() if n.lower().endswith(".shp"))
    g = gpd.read_file(f"zip://{DIR / 'PARCEL2026.zip'}!{shp}", columns=["Acct"]).to_crs(CRS)
    g["pid"] = g["Acct"].astype(str).str.strip()
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    g["geometry"] = g.geometry.make_valid().buffer(0)  # some outlines are self-intersecting: repaired before merging the parts of a parcel
    g = g[~g.geometry.is_empty].dissolve("pid", as_index=False)[["pid", "geometry"]]
    have = set(g["pid"])
    a["pid"] = np.where(a["parcel"].isin(have), a["parcel"], np.where(a["acct"].isin(have), a["acct"], None))
    a.attrs["unplaced"] = {"accounts": int(a["pid"].isna().sum()), "tax": float(a.loc[a["pid"].isna(), "tax"].sum())}
    attrs = dict(a.attrs)
    a = a[a["pid"].notna()]
    # stacked outlines (one drawn per account) count once: centres within 2 m and areas within 1%, as in Houston
    ctr = g.geometry.centroid
    g["key"] = ((ctr.x / 2).round().astype("int64").astype(str) + "_" + (ctr.y / 2).round().astype("int64").astype(str) + "_"
                + (np.log(g.geometry.area.clip(lower=1)) * 100).round().astype("int64").astype(str))
    a["key"] = a["pid"].map(g.set_index("pid")["key"])
    rank = {"exempt": 0, "other": 1, "farm": 2, "vacant": 3, "industrial": 4, "commercial": 5, "houses": 6, "plexes": 7, "condos": 8, "apartments": 9}
    m = a.sort_values("TOT_VAL", ascending=False).groupby("key").agg(
        tax=("tax", "sum"), value=("TOT_VAL", "sum"), land=("LAND_VAL", "sum"), bld=("IMPR_VAL", "sum"), homes=("homes", "sum"), desc=("desc", "first"),
        group=("group", lambda s: max(s, key=lambda x: rank.get(x, 1)) if (s != "exempt").any() else "exempt"), **{k: (k, "sum") for k in FLOOR_KEYS})
    shapes = g.drop_duplicates("key").set_index("key")
    p = gpd.GeoDataFrame(m.reset_index(), geometry=shapes.geometry.reindex(m.index).values, crs=CRS)
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    built = p["bld"] > 0
    p.loc[p["group"].isin(["commercial", "industrial"]) & ~built, "group"] = "vacant"
    p["built"] = built
    p.attrs.update(attrs)
    return p


def streets() -> gpd.GeoSeries:
    f = DIR / "tl_roads_48113.zip"
    if not f.exists():
        r = requests.get(TIGER, timeout=600, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        f.write_bytes(r.content)
    r = gpd.read_file(f"zip://{f}")
    return r[r["MTFCC"].isin(KEEP)].to_crs(CRS).geometry


def build() -> None:
    p = lots()
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & ~p["group"].isin(["vacant", "farm"])
    spend = {"streets": float(STREETS), "every_lot": float(EVERY_LOT), "taxed_lot": float(TOTAL - STREETS - EVERY_LOT)}
    rd = streets()
    x0, y0, x1, y1 = p.total_bounds
    rd = gpd.clip(gpd.GeoSeries(rd, crs=CRS).cx[x0 - 100:x1 + 100, y0 - 100:y1 + 100], p.geometry.buffer(60).union_all().simplify(20))
    cost, info = spread(p, rd, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Dallas", "country": "United States", "centre": [32.78, -96.80], "year": 2026, "currency": "USD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups,
               "unplaced": p.attrs.get("unplaced")}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Dallas: tax ${summary['tax_total'] / 1e6:,.0f}M on {len(p):,} lots (not placed: {p.attrs['unplaced']['accounts']:,} accounts, "
          f"${p.attrs['unplaced']['tax'] / 1e6:,.1f}M); budget ${info['total'] / 1e6:,.0f}M; cost to tax {k:.3f}; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero; homes {p['homes'].sum():,.0f} ({p.attrs.get('apartments_from_area', 0):,} apartment accounts from area)")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
