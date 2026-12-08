"""London on one map: the 33 billing authorities (the 32 boroughs and the City of London) as members of one region,
each with its own council tax, its own share of business rates and its own spending, on one grid.

London has no open lot outlines, so the 2021 census output areas (about 6 hectares each) stand in for lots:
- homes: each small area's (LSOA's) homes by council tax band at 31 March 2026 (VOA, CTSOP1.1), shared over its
  output areas by their 2021 census households, each band at its 2026-27 council tax for the authority (MHCLG,
  Table 9: two adults, the GLA precept included); houses and flats apart from CTSOP3.1;
- business properties: the VOA's 2026 rating list at their postcodes' output areas (ONSPD, August 2026), rateable
  value times the 2026-27 multipliers, small business rate relief approximated, and 67% counted: the boroughs keep
  30% and the GLA 37%, and central government's 33% goes to the rest of England.
Costs: each authority's 2026-27 budget by service (MHCLG, RA), schools left out as elsewhere, plus the GLA's police
and fire spending shared by council tax base; highways and transport and environmental services (waste, street
cleaning) along the streets (OpenStreetMap, Geofabrik's Greater London extract, trunk roads and motorways left out:
TfL and National Highways run them), cultural services (parks, libraries, leisure) over all land, the rest over land
with homes or businesses.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.london_fetch   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.london
"""
from __future__ import annotations

import re
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "london", 27700  # British National Grid
DIR = RAW / "london"
CT11 = DIR / "CTSOP_1_1" / "CTSOP_1_1" / "CTSOP1_1_2026_03_31.csv"
CT31 = DIR / "CTSOP_3_1__1_" / "CTSOP_3_1" / "CTSOP3_1_2026_03_31.csv"
BANDS = list("abcdefgh")
RATIO = dict(zip(BANDS, np.array([6, 7, 8, 9, 11, 13, 15, 18]) / 9))
LOCAL_SHARE = 0.67  # boroughs 30%, GLA 37%
RHL = re.compile(r"SHOP|STORE\b|RESTAURANT|CAFE|PUBLIC HOUSE|\bPUB\b|\bBAR\b|WINE BAR|NIGHTCLUB|HOTEL|GUEST HOUSE|HOSTEL|CINEMA|THEATRE|GYM|"
                 r"HEALTH (AND|&) FITNESS|LEISURE|SALON|TAKEAWAY|SHOWROOM|SUPERMARKET|HAIRDRESS|BETTING|LAUNDERETTE")
INDUSTRIAL = re.compile(r"WAREHOUSE|FACTORY|WORKSHOP|WORKS\b|DEPOT|INDUSTRIAL|STORAGE|YARD")
# RA 2026-27 columns (row 9 of RA_LA_Data_2026-27), £ thousands
RA = {"highways": 28, "children": 37, "adults": 56, "public_health": 79, "housing": 87, "cultural": 94, "environment": 123,
      "planning": 132, "police": 133, "fire": 134, "central": 146, "other": 147}
CLASS = {"other": "other", "houses": "houses", "flats": "multi", "commercial": "commercial", "industrial": "industrial", "exempt": "public", "parks": "public"}
# land no one pays council tax or business rates on, cut out of the output areas (which cover all land) as its own lots
GREEN = ["park", "forest", "grass", "meadow", "recreation_ground", "cemetery", "allotments", "nature_reserve", "heath", "scrub"]
MIN_OPEN = 5_000  # m², half a hectare
LABELS = {"other": "Transport, utilities and other", "houses": "Mostly houses", "flats": "Mostly flats and maisonettes", "commercial": "Mostly shops, offices and other businesses",
          "industrial": "Mostly warehouses, factories and workshops", "exempt": "No homes or business properties",
          "parks": "Parks, woods, cemeteries and water"}


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce").fillna(0)


def multiplier(rv: pd.Series, rhl: pd.Series) -> pd.Series:
    """2026-27 multipliers: under £51,000, under £500,000, and from £500,000 (retail, hospitality and leisure lower)."""
    m = np.where(rv < 51_000, np.where(rhl, 0.382, 0.432), np.where(rv < 500_000, np.where(rhl, 0.43, 0.48), 0.508))
    relief = np.clip((rv - 12_000) / 3_000, 0, 1)  # small business rate relief: none paid under £12,000, tapering to £15,000
    return pd.Series(m * relief, index=rv.index)


def authorities() -> tuple[pd.DataFrame, pd.DataFrame]:
    ct = pd.read_csv(CT11, dtype=str, encoding="utf-8-sig")
    la = ct[(ct["geography"] == "LAUA") & ct["ecode"].str.startswith("E09")]
    ba = dict(zip(la["ba_code"], la["ecode"]))
    # the small areas carry no authority code, but their names start with the authority's ("Camden 001A")
    lsoa = ct[ct["geography"] == "LSOA"].copy()
    lsoa["la"] = lsoa["area_name"].str.replace(r"\s+\S+$", "", regex=True).map(dict(zip(la["area_name"], la["ecode"])))
    lsoa = lsoa[lsoa["la"].notna()].copy()
    for b in BANDS:
        lsoa[b] = num(lsoa[f"band_{b}"])
    t9 = pd.read_excel(DIR / "ct_levels_2026-27.ods", sheet_name="Table_9", engine="odf", header=2)
    t9 = t9[t9["ONS Code"].astype(str).str.startswith("E09")].set_index("ONS Code")
    amount = pd.DataFrame({b: pd.to_numeric(t9[f"Band {b.upper()}" if b != "g" else "Band G "], errors="coerce") for b in BANDS})
    la = la.assign(name=la["ecode"].map(t9["Authority"]), ba=la["ba_code"]).set_index("ecode")[["name", "ba"]]
    lsoa["ct"] = sum(lsoa[b] * lsoa["la"].map(amount[b]) for b in BANDS)  # council tax before discounts and support
    lsoa["base"] = sum(lsoa[b] * RATIO[b] for b in BANDS)  # band D equivalents, for sharing the GLA's police and fire
    t3 = pd.read_csv(CT31, dtype=str, encoding="utf-8-sig")
    t3 = t3[(t3["geography"] == "LSOA") & (t3["band"] == "All") & t3["ecode"].isin(lsoa["ecode"])].set_index("ecode")
    totals = [c for c in t3.columns if c.endswith("_total")]
    flats = num(t3["flat_mais_total"]) / sum(num(t3[c]) for c in totals).replace(0, np.nan)
    lsoa["flats"] = lsoa["ecode"].map(flats).fillna(0)
    return la, lsoa.set_index("ecode")[["la", "ct", "base", "flats"] + BANDS]


def businesses(ba: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    z = zipfile.ZipFile(DIR / "ndr2026_listentries.zip")
    name = next(n for n in z.namelist() if n.endswith("baseline-csv.csv"))
    rows = pd.read_csv(z.open(name), sep="*", header=None, usecols=[1, 4, 5, 6, 14, 17], dtype=str, quoting=3, encoding="latin-1")
    rows.columns = ["ba", "code", "desc", "uarn", "postcode", "rv"]
    rows = rows[rows["ba"].isin(ba)].copy()
    rows["rv"] = num(rows["rv"])
    pc = pd.read_csv(zipfile.ZipFile(DIR / "onspd_aug2026.zip").open("Data/ONSPD_AUG_2026_UK.csv"), dtype=str,
                     usecols=["pcds", "lad26cd", "oa21cd"])
    pc = pc[pc["lad26cd"].astype(str).str.startswith("E09")]
    rows["oa"] = rows["postcode"].astype(str).str.upper().str.strip().map(dict(zip(pc["pcds"], pc["oa21cd"])))
    desc = rows["desc"].astype(str).str.upper()
    rows["tax"] = rows["rv"] * multiplier(rows["rv"], desc.str.contains(RHL)) * LOCAL_SHARE
    rows["industrial"] = desc.str.contains(INDUSTRIAL)
    info = {"properties": int(len(rows)), "rateable_value": float(rows["rv"].sum()), "placed_pct": float(rows["oa"].notna().mean() * 100),
            "placed_rv_pct": float(rows.loc[rows["oa"].notna(), "rv"].sum() / rows["rv"].sum() * 100)}
    return rows[rows["oa"].notna()], info


def budgets(la: pd.DataFrame, lsoa: pd.DataFrame) -> dict[str, dict]:
    r = pd.read_excel(DIR / "ra_2026-27_part1.ods", sheet_name="RA_LA_Data_2026-27", engine="odf", header=None)
    d = r.iloc[10:].copy()
    d.columns = range(d.shape[1])
    def val(row, c) -> float:
        v = pd.to_numeric(row[c], errors="coerce")
        return 0.0 if pd.isna(v) else float(v) * 1000
    gla = d[d[2].astype(str).str.strip() == "Greater London Authority"].iloc[0]
    gla_pf = val(gla, RA["police"]) + val(gla, RA["fire"])
    base = lsoa.groupby("la")["base"].sum()
    rows = {code: d[d[1].astype(str).str.strip() == code].iloc[0] for code in la.index}
    have = {code: {k: val(r, c) for k, c in RA.items()} for code, r in rows.items()
            if pd.to_numeric(pd.Series([r[c] for c in RA.values()]), errors="coerce").notna().any()}
    # an authority that sent no return (Greenwich, for 2026-27): each service at the others' spending per band D
    # equivalent home, times its own council tax base
    per = {k: sum(v[k] for v in have.values()) / base[list(have)].sum() for k in RA}
    out = {}
    for code in la.index:
        imputed = code not in have
        v = have.get(code) or {k: per[k] * base[code] for k in RA}
        streets = max(v["highways"], 0) + max(v["environment"], 0)  # parking income can make highways negative (Westminster)
        every = max(v["cultural"], 0)
        rest = sum(x for k, x in v.items() if k not in ("highways", "environment", "cultural"))
        gla_share = gla_pf * base[code] / base.sum()
        out[code] = {"streets": streets, "every_lot": every, "taxed_lot": max(rest, 0) + gla_share, "services": v, "gla_police_fire": gla_share,
                     "imputed": imputed}
        if imputed:
            print(f"  {la.loc[code, 'name']}: no 2026-27 return; services estimated from the other authorities, £{sum(v.values()) / 1e6:,.0f}M")
    return out


def open_land(oa: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Each output area split into the part with its homes and businesses and its parks, woods and water (OpenStreetMap
    land use and water polygons of half a hectare or more): two lots where it has both."""
    src = f"zip://{DIR / 'greater-london-osm.shp.zip'}!"
    green = gpd.read_file(src + "gis_osm_landuse_a_free_1.shp", columns=["fclass"])
    water = gpd.read_file(src + "gis_osm_water_a_free_1.shp", columns=["fclass"])
    o = pd.concat([green[green["fclass"].isin(GREEN)], water], ignore_index=True).to_crs(CRS)
    o = o[o.geometry.area >= MIN_OPEN]
    gi, oi = np.asarray(shapely.make_valid(o.geometry.values)), np.asarray(oa.geometry.values)
    ai, gj = shapely.STRtree(gi).query(oi, predicate="intersects")
    pieces = gpd.GeoDataFrame({"oa": ai}, geometry=shapely.intersection(oi[ai], gi[gj]), crs=CRS)
    pieces = pieces[pieces.geometry.area > 0]
    opened = pieces.dissolve(by="oa").geometry  # the open land in each output area
    built = oa.copy()
    built.loc[opened.index, "geometry"] = shapely.difference(oi[opened.index], opened.values)
    built = built[built.geometry.area > 1]  # an output area all of open land keeps no built part
    parks = oa.loc[opened.index, ["OA21CD", "LSOA21CD", "la"]].copy()
    parks = gpd.GeoDataFrame(parks, geometry=opened.values, crs=CRS)
    parks = parks[parks.geometry.area >= MIN_OPEN / 5]
    for c in ("households", "ct", "nndr", "rv", "ind_rv", "tax", "value", "land", "flats"):
        parks[c] = 0.0
    parks["group"], parks["taxed"], parks["served"] = "parks", False, False
    # an output area whose homes or businesses would be left without land keeps its whole area
    lost = oa.index[(oa["tax"] > 0) & ~oa.index.isin(built.index)]
    built = pd.concat([built, oa.loc[lost]])
    return gpd.GeoDataFrame(pd.concat([built, parks], ignore_index=True), geometry="geometry", crs=CRS)


def build() -> None:
    la, lsoa = authorities()
    biz, binfo = businesses(dict(zip(la["ba"], la.index)))
    hh = pd.read_csv(DIR / "ts041" / "census2021-ts041-oa.csv")
    hh = dict(zip(hh["geography code"], hh.iloc[:, -1]))
    oa = gpd.read_parquet(DIR / "oa2021.parquet")
    oa = oa[oa["LSOA21CD"].isin(lsoa.index)].to_crs(CRS).reset_index(drop=True)
    oa["households"] = oa["OA21CD"].map(hh).fillna(0)
    share = oa["households"] / oa.groupby("LSOA21CD")["households"].transform("sum").replace(0, np.nan)
    area = pd.Series(oa.geometry.area.values, index=oa.index)
    share = share.fillna(area / area.groupby(oa["LSOA21CD"]).transform("sum"))  # small areas without households: by area
    oa["la"] = oa["LSOA21CD"].map(lsoa["la"])
    oa["ct"] = oa["LSOA21CD"].map(lsoa["ct"]) * share
    oa["flats"] = oa["LSOA21CD"].map(lsoa["flats"])
    by = biz.groupby("oa").agg(nndr=("tax", "sum"), rv=("rv", "sum"), ind_rv=("rv", lambda s: s[biz.loc[s.index, "industrial"]].sum()))
    oa = oa.join(by, on="OA21CD").fillna({"nndr": 0.0, "rv": 0.0, "ind_rv": 0.0})
    oa["tax"] = oa["ct"] + oa["nndr"]
    oa["group"] = np.where(oa["tax"] <= 0, "exempt", np.where(oa["nndr"] > oa["ct"], np.where(oa["ind_rv"] > oa["rv"] / 2, "industrial", "commercial"),
                                                            np.where(oa["flats"] >= 0.5, "flats", "houses")))
    oa["value"], oa["land"] = 0.0, 0.0  # homes have bands, not values; business properties have rents
    oa["taxed"] = oa["tax"] > 0
    oa["served"] = oa["taxed"]
    whole = oa.geometry.area.sum()
    oa = open_land(oa)
    oa["homes"] = oa["households"]  # the 2021 census households (parks have none)
    print(f"open land cut out: {oa.loc[oa['group'] == 'parks'].geometry.area.sum() / whole * 100:.1f}% of the output areas' area")
    roads = gpd.read_file(f"zip://{DIR / 'greater-london-osm.shp.zip'}!gis_osm_roads_free_1.shp", columns=["fclass"]).to_crs(CRS)
    roads = roads[roads["fclass"].isin(["primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "service"])]
    money = budgets(la, lsoa)
    parts, members = [], []
    for code, row in la.iterrows():
        p = oa[oa["la"] == code].reset_index(drop=True)
        shape = p.geometry.union_all()
        s = gpd.clip(roads, shape).geometry
        b = money[code]
        cost, info = spread(p, s, {w: b[w] for w in ("streets", "every_lot", "taxed_lot")})
        p["cost"] = cost  # scaled below, over London as a whole
        p["cls"] = p["group"].map(CLASS)
        p = classify(p, other_group="other", homes_by_lot=False)  # subgroups; transport and utilities to other
        p["mun"] = code
        parts.append(p)
        members.append({"code": code, "name": row["name"], "info": info, "b": b, "shape": shape})
    # business rates are shared across London (the GLA's 37%, and the boroughs' shares evened out between them), so
    # London is scaled as one city: its squares add up to zero together, not borough by borough
    k = sum(p["tax"].sum() for p in parts) / sum(p["cost"].sum() for p in parts)
    for p, mm in zip(parts, members):
        code, info, b, shape = mm["code"], mm["info"], mm["b"], mm["shape"]
        row = la.loc[code]
        p["cost"] *= k
        p["net"] = p["tax"] - p["cost"]
        groups = groups_table(p, LABELS)
        for r in groups:
            r["class"] = CLASS.get(r["key"], "other")
        box = gpd.GeoSeries([shape.envelope], crs=CRS).to_crs(4326).total_bounds
        mm.clear()
        mm.update({"code": code, "name": row["name"], "tax_total": float(p["tax"].sum()), "council_tax": float(p["ct"].sum()),
                   "business_rates": float(p["nndr"].sum()), "lot_ha": float(p.geometry.area.sum() / 1e4), "cost_to_tax": k,
                   "cost_total": float(p["cost"].sum()), "net_total": float(p["net"].sum()),
                   "budget": {**info, "services": b["services"], "gla_police_fire": b["gla_police_fire"], "imputed": b["imputed"]}, "groups": groups,
                   "box": [round(float(v), 4) for v in box]})
        houses = next((r for r in groups if r["key"] == "houses"), None)
        flats = next((r for r in groups if r["key"] == "flats"), None)
        print(f"  {row['name']}: net £{p['net'].sum() / 1e6:+,.0f}M; {len(p):,} output areas, council tax £{p['ct'].sum() / 1e6:,.0f}M, business rates (67%) £{p['nndr'].sum() / 1e6:,.0f}M, "
              f"spending £{info['total'] / 1e6:,.0f}M ({info['placed_pct']:.0f}% of street points placed); houses {(houses or {}).get('ratio') or 0:.2f}, "
              f"flats {(flats or {}).get('ratio') or 0:.2f}")
    p = gpd.GeoDataFrame(pd.concat([q[[c for c in ["tax", "cost", "net", "value", "land", "cls", "group", "mun", "geometry", "homes", "sub", "f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"] if c in q]] for q in parts], ignore_index=True),
                         geometry="geometry", crs=CRS)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Greater London", "country": "United Kingdom", "centre": [51.5074, -0.1278], "year": 2026, "currency": "GBP",
            "heights": False, "member_noun": "Borough", "all_label": "All of London (33 authorities)",
            "tax_note": "London’s tax here is council tax, the Mayor’s precept included, and the 67% of business rates kept in London.",
            "members": [{"code": m["code"], "name": m["name"], "box": m["box"]} for m in members]}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    total = sum(m["budget"]["total"] for m in members)
    summary = {**{k: v for k, v in meta.items() if k != "members"}, "region": True, "in_tables": True, "members": members,
               "tax_total": float(p["tax"].sum()), "budget": {"total": float(total)}, "businesses": binfo,
               "cost_to_tax": float(p["tax"].sum() / total), "left_out": 0.0, "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)),
               "cells_surplus": int((g.net > 0).sum()), "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()),
               "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"London: {len(members)} authorities, {len(p):,} output areas, tax £{summary['tax_total'] / 1e6:,.0f}M (business properties "
          f"{binfo['properties']:,}, {binfo['placed_rv_pct']:.1f}% of rateable value placed); {len(g):,} squares, {summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax £{r['tax_ha']:,.0f}/ha, cost £{r['cost_ha']:,.0f}/ha, balance £{r['net_ha']:,.0f}/ha on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
