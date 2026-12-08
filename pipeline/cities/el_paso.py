"""El Paso: every parcel's City of El Paso property tax for tax year 2026 (FY2027) against the City's FY2027 General
Fund and debt service, spread as in DECISIONS.md.

El Paso Central Appraisal District's 2026 certified export (el_paso_fetch: entity CEP) gives each property's City
taxable value after its exemptions, so each property's tax is that value times 0.798% (the FY2027 rate, ordinance
019904; no freeze ceilings on the roll). Business personal property and mobile homes on rented land (personal property in Texas) are left out, as for the other Texas cities.

Costs: the FY2027 Adopted Budget Book: the General Fund by department ($658,495,045, p. 153) and the Debt Service Fund
($120,939,420, p. 30). Streets and Maintenance along the streets; parks and debt service over every lot; the rest
over taxed lots with buildings. Environmental services (rubbish), the water utility, the airport and Sun Metro are their
own funds.

Lots: EPCAD's 2026 parcels (by property id; owner fields not read). Homes: one per house, townhouse or mobile home, two
to six for the roll's duplex to sixplex codes, and apartments one per 900 square feet of 85% of their main areas.
Floor area: the improvements' main areas (APPRAISAL_IMPROVEMENT_DETAIL). The commercial buildings' occupancy classes
come with no descriptions, so El Paso has no floor space by use; its zoning names land uses for classify().

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.el_paso
"""
from __future__ import annotations

import glob
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import RAW, WEB, classify, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "el-paso", 32613  # WGS 84 / UTM zone 13N
DIR = RAW / SLUG
RATE = 0.798 / 100
GF, DEBT = 658_495_045, 120_939_420
STREETS, PARKS = 67_451_676, 56_039_108  # Streets and Maintenance; Parks and Recreation
TOTAL, EVERY_LOT = GF + DEBT, PARKS + DEBT
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_48141_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
LABELS = {"houses": "Houses", "condos": "Townhouses", "plexes": "Duplexes to sixplexes", "apartments": "Apartment buildings",
          "commercial": "Commercial", "industrial": "Industrial", "exempt": "Exempt and public land", "vacant": "Vacant land",
          "farm": "Farms and ranches", "other": "Transport, utilities and other"}
CLASS = {"houses": "houses", "condos": "multi", "plexes": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial",
         "exempt": "public", "vacant": "vacant", "farm": "other", "other": "other"}
PLEX = {"A51": 2, "B1": 2, "A53": 3, "B3": 3, "A54": 4, "B4": 4, "B9": 4, "A55": 5, "B5": 5, "B7": 5, "A56": 6, "B6": 6, "B8": 6}
MAIN = re.compile(r"^(MA\d?|MU|MG|M|M\+|ME-?|BAS|MB\d)$")  # main, upper, ground, additions, enclosed, basements: floor area


def group_of(sc: str) -> str:
    sc = str(sc).strip().upper()
    if sc in ("A1", "A2", "A6", "A9", "E1", "E2"):
        return "houses"
    if sc == "A4":
        return "condos"
    if sc in PLEX:
        return "plexes"
    if sc in ("A5", "A52", "A5C", "B2"):
        return "apartments"
    if sc in ("A7", "A8", "D7", "D8", "D9") or sc.startswith("C"):
        return "vacant"
    if sc.startswith("D") or sc in ("E", "E3"):
        return "farm"
    if sc.startswith("F") and sc != "F2":
        return "commercial"
    if sc == "F2":
        return "industrial"
    if sc.startswith("X"):
        return "exempt"
    return "other"  # J (utilities, railroads), G (minerals), A3 (auxiliary improvements alone)


def zone_words(z: str) -> str:
    """El Paso's zoning districts in the words classify() reads."""
    z = str(z).upper().strip()
    if z.startswith("M-2") or z.startswith("M-3"):
        return "heavy industry"
    if z.startswith(("M-1", "Q", "PMD")):
        return "light manufacturing"
    if z.startswith(("C-", "SC")):
        return "retail"
    if z.startswith("A-O"):
        return "office"
    return ""


def accounts() -> pd.DataFrame:
    e = pd.read_parquet(DIR / "city_entity.parquet")[["prop_id", "taxable_val"]]
    pr = pd.read_parquet(DIR / "city_property.parquet")
    m = e.merge(pr, on="prop_id", how="left")
    # real property only: the City's entity rows also carry business personal property and mobile homes on rented land
    # (personal property in Texas), left out as for the other Texas cities
    m = m[m["prop_type_cd"].fillna("").str.strip().eq("R")].copy()
    num = lambda c: pd.to_numeric(m[c], errors="coerce").fillna(0.0)  # noqa: E731
    m["taxable"] = num("taxable_val")
    m["land"] = num("land_hstd_val") + num("land_non_hstd_val")
    m["bld"] = num("imprv_hstd_val") + num("imprv_non_hstd_val")
    m["value"] = num("market_value")
    sc = m["imprv_state_cd"].fillna("").str.strip()
    m["sc"] = sc.where(sc.ne(""), m["land_state_cd"].fillna("").str.strip()).str.upper()
    m["group"] = m["sc"].map(group_of)
    m["tax"] = m["taxable"] * RATE
    m.loc[(m["taxable"] <= 0) & ~m["group"].isin(["farm", "other"]), "group"] = "exempt"  # a lot paying nothing is public or charitable land
    d = pd.read_parquet(DIR / "city_details.parquet")
    d = d[d["det_type"].str.strip().str.match(MAIN.pattern)]
    floor = d.groupby("prop_id")["area"].sum()
    m["floor_sf"] = m["prop_id"].map(floor).fillna(0.0)
    m["homes"] = np.select([m["group"].isin(["houses", "condos"]), m["group"].eq("plexes"), m["group"].eq("apartments")],
                           [1.0, m["sc"].map(PLEX).fillna(2).astype(float), np.maximum(5.0, (m["floor_sf"] * 0.85 / 900).round())], 0.0)
    m.loc[m["sc"].eq("A3"), "homes"] = 0.0
    m["geo_id"] = m["geo_id"].fillna("").str.strip()
    return m


def lots() -> gpd.GeoDataFrame:
    m = accounts()
    gdb = glob.glob(str(DIR / "parcels" / "**" / "*.gdb"), recursive=True)[0]
    g = gpd.read_file(gdb, layer="Parcel_2026", columns=["PROP_ID", "GEO_ID", "ZONING"]).to_crs(CRS)  # owner fields not read
    g["pid"] = pd.to_numeric(g["PROP_ID"], errors="coerce").fillna(0).astype("int64").astype(str)
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    g["geometry"] = g.geometry.make_valid().buffer(0)
    g = g[~g.geometry.is_empty].reset_index(drop=True)
    ctr = g.geometry.centroid  # stacked outlines (a condominium's units drawn again) count once: centres within 2 m, areas within 1%
    g["key"] = ((ctr.x / 2).round().astype("int64").astype(str) + "_" + (ctr.y / 2).round().astype("int64").astype(str) + "_"
                + (np.log(g.geometry.area.clip(lower=1)) * 100).round().astype("int64").astype(str))
    by_pid = g.drop_duplicates("pid").set_index("pid")["key"]
    by_geo = g.assign(geo=g["GEO_ID"].fillna("").astype(str).str.strip()).drop_duplicates("geo").set_index("geo")["key"]
    m["key"] = m["prop_id"].map(by_pid)
    m["key"] = m["key"].fillna(m["geo_id"].map(by_geo))
    # improvements on leased land and units carry their land's geo id with a suffix: the first 13 characters (block and lot) find it
    by_pre = g.assign(pre=g["GEO_ID"].fillna("").astype(str).str.strip().str[:13]).query("pre != ''").drop_duplicates("pre").set_index("pre")["key"]
    m["key"] = m["key"].fillna(m["geo_id"].str[:13].map(by_pre).where(m["geo_id"].ne("")))
    m.attrs["unplaced"] = {"accounts": int(m["key"].isna().sum()), "tax": float(m.loc[m["key"].isna(), "tax"].sum())}
    attrs = dict(m.attrs)
    m = m[m["key"].notna()]
    zone = g.drop_duplicates("key").set_index("key")["ZONING"].fillna("").astype(str)
    rank = {"exempt": 0, "other": 1, "farm": 2, "vacant": 3, "industrial": 4, "commercial": 5, "houses": 6, "plexes": 7, "condos": 8, "apartments": 9}
    a = m.sort_values("value", ascending=False).groupby("key").agg(
        tax=("tax", "sum"), value=("value", "sum"), land=("land", "sum"), bld=("bld", "sum"), homes=("homes", "sum"), floor_sf=("floor_sf", "sum"),
        sc=("sc", "first"), group=("group", lambda s: max(s, key=lambda x: rank.get(x, 1)) if (s != "exempt").any() else "exempt"))
    shapes = g.drop_duplicates("key").set_index("key")
    p = gpd.GeoDataFrame(a.reset_index(), geometry=shapes.geometry.reindex(a.index).values, crs=CRS)
    p["desc"] = (zone.reindex(p["key"]).values.astype(str))
    p["desc"] = p["desc"].map(zone_words) + " | " + p["desc"] + " | " + p["sc"]
    p.loc[p["sc"].str.startswith("J"), "desc"] += " | utility railroad"
    p["floor"] = p["floor_sf"] * 0.092903
    p = p[p.geometry.area > 0].reset_index(drop=True)
    built = p["bld"] > 0
    p.loc[p["group"].isin(["commercial", "industrial"]) & ~built, "group"] = "vacant"
    p["built"] = built
    p.attrs.update(attrs)
    return p


def streets() -> gpd.GeoSeries:
    f = DIR / "tl_roads_48141.zip"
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
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups from zoning; transport and utilities to other
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "El Paso", "country": "United States", "centre": [31.76, -106.44], "year": 2026, "currency": "USD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups,
               "unplaced": p.attrs.get("unplaced")}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"El Paso: tax ${summary['tax_total'] / 1e6:,.0f}M on {len(p):,} lots (not placed: {p.attrs['unplaced']['accounts']:,} accounts, "
          f"${p.attrs['unplaced']['tax'] / 1e6:,.1f}M); budget ${info['total'] / 1e6:,.0f}M; cost to tax {k:.3f}; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero; homes {p['homes'].sum():,.0f}")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
