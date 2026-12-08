"""Houston: every parcel's City of Houston property tax for tax year 2026 (FY2027) against the City's FY2027 General
Fund and debt service, spread as in DECISIONS.md.

Harris Central Appraisal District's 2026 roll (its public data downloads) gives each account's taxable value for the
City (tax district 061, jur_value.txt) after its exemptions (the 20% homestead exemption and the City's $260,000 for
owners over 65 or disabled), so each account's tax is that value times 0.519190% (the FY2027 rate, unchanged). The
City's tax increment reinvestment zones keep the City's levy on growth inside them: it counts as City tax here, as
Columbus's tax increment financing does (the City's levy on the land, whichever fund it reaches).

Costs: the FY2027 adopted General Fund by department with debt service ($3,431.8M; htxbudget.com's explorer, built on
the City's FY2027 Proposed Budget spreadsheet, adopted about equal to proposed), less two revenue lines it lists among
them ($124M of right-of-way and administrative fees). Parks and debt service over every lot; the rest (police, fire,
health, the library, the courts and the offices) over taxed lots with buildings. Streets are kept from the Dedicated
Drainage and Street Renewal Fund (ReBuild Houston) and solid waste moved to a fee in FY2027, both outside the General
Fund: no street pool, as in Austin. Water and sewers are the Combined Utility System's.

Lots: HCAD's parcels (Parcels.gdb, by account; owner fields not read); accounts with no parcel of their own join their
master account's through HCAD's parcel tieback. Homes: one per house, condominium or townhouse account; two, three or
four for HCAD's duplex, triplex and fourplex buildings; apartments by the units HCAD records on their buildings.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.houston
"""
from __future__ import annotations

import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import RAW, WEB, classify, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "houston", 32615  # WGS 84 / UTM zone 15N
DIR = RAW / SLUG
RATE = 0.519190 / 100
GF_TOTAL, REVENUE_LINES = 3431.8, 100.0 + 24.0  # $M; the explorer lists right-of-way and administrative fee revenue among departments
PARKS, DEBT, PUBLIC_WORKS = 72.0, 430.0, 1.2
TOTAL = GF_TOTAL - REVENUE_LINES
STREETS, EVERY_LOT = PUBLIC_WORKS, PARKS + DEBT
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_48201_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
LABELS = {"houses": "Houses", "condos": "Condominiums and townhouses", "plexes": "Duplexes to fourplexes", "apartments": "Apartment buildings",
          "commercial": "Commercial", "industrial": "Industrial", "exempt": "Exempt and public land", "vacant": "Vacant land and builders' lots",
          "farm": "Farms and ranches", "other": "Transport, utilities and other"}
CLASS = {"houses": "houses", "condos": "multi", "plexes": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial",
         "exempt": "public", "vacant": "vacant", "farm": "other", "other": "other"}


def group_of(sc: str) -> str:
    sc = str(sc).strip().upper()
    if sc in ("A1", "A2", "A3", "A4", "O2", "M3"):
        return "houses"
    if sc == "Z0":
        return "vacant"
    if sc.startswith("Z"):
        return "condos"
    if sc == "B1":
        return "apartments"
    if sc in ("B2", "B3", "B4"):
        return "plexes"
    if sc in ("C1", "C2", "C3", "O1"):
        return "vacant"
    if sc[:1] in ("D", "E") or sc in ("1D1", "TMBR"):
        return "farm"
    if sc == "F1":
        return "commercial"
    if sc == "F2":
        return "industrial"
    if sc[:1] == "X":
        return "exempt"
    return "other"  # J (utilities, railroads, pipelines), G (minerals) and the rest


def accounts() -> pd.DataFrame:
    j = pd.read_parquet(DIR / "city_061.parquet")
    j = j.groupby("acct", as_index=False).agg(taxable=("taxable_val", "sum"), appraised=("appraised_val", "sum"))
    z = zipfile.ZipFile(DIR / "Real_acct_owner.zip")
    a = pd.read_csv(z.open("real_acct.txt"), sep="\t", dtype=str, encoding="latin-1",  # no owner or mailing fields
                    usecols=["acct", "state_class", "land_val", "bld_val", "tot_mkt_val", "acreage", "bld_ar"])
    a["acct"] = a["acct"].str.strip()
    m = j.merge(a, on="acct", how="left")
    for c in ("land_val", "bld_val", "tot_mkt_val", "acreage", "bld_ar"):
        m[c] = pd.to_numeric(m[c], errors="coerce").fillna(0.0)
    m["sc"] = m["state_class"].fillna("").str.strip().str.upper()
    m["group"] = m["sc"].map(group_of)
    m["tax"] = m["taxable"] * RATE
    m.loc[m["group"].eq("vacant") & (m["taxable"] <= 0), "group"] = "exempt"  # a vacant lot paying nothing is public or charitable land
    # the classes in words, and each account's main building's type (HCAD's building type codes) for classify()
    codes = zipfile.ZipFile(DIR / "Code_description_real.zip")
    sc_desc = pd.read_csv(codes.open("desc_r_01_state_class.txt"), sep="\t", dtype=str, encoding="latin-1").iloc[:, [0, 2]]
    sc_desc = dict(zip(sc_desc.iloc[:, 0].str.strip(), sc_desc.iloc[:, 1].str.strip()))
    bt = pd.read_csv(codes.open("desc_r_02_building_type_code.txt"), sep="\t", dtype=str, encoding="latin-1")
    bt = dict(zip(bt.iloc[:, 0].str.strip(), bt.iloc[:, 1].str.strip()))
    b = zipfile.ZipFile(DIR / "Real_building_land.zip")
    bo = pd.read_csv(b.open("building_other.txt"), sep="\t", dtype=str, encoding="latin-1", usecols=["acct", "impr_tp", "units", "im_sq_ft"])
    bo["acct"] = bo["acct"].str.strip()
    bo["units"] = pd.to_numeric(bo["units"], errors="coerce").fillna(0)
    bo["im_sq_ft"] = pd.to_numeric(bo["im_sq_ft"], errors="coerce").fillna(0)
    main = bo.sort_values("im_sq_ft", ascending=False).drop_duplicates("acct").set_index("acct")["impr_tp"].str.strip()
    units = bo.groupby("acct")["units"].sum()
    br = pd.read_csv(b.open("building_res.txt"), sep="\t", dtype=str, encoding="latin-1", usecols=["acct", "impr_tp"])
    br["acct"] = br["acct"].str.strip()
    per = br["impr_tp"].str.strip().map({"1002": 2.0, "1003": 3.0, "1004": 4.0}).fillna(1.0)  # duplex, triplex, fourplex
    res_homes = per.groupby(br["acct"]).sum()
    m["desc"] = (m["acct"].map(main).map(bt).fillna("") + " | " + m["sc"].map(sc_desc).fillna("")).str.strip(" |")
    m.loc[m["sc"].str.startswith("J"), "desc"] += " | utility railroad pipeline"
    # apartments: one home per 900 sq ft of 85% of the building area (HCAD's 'units' on commercial buildings isn't dwelling units:
    # one complex of 1.95 million sq ft shows 311,808)
    flats = np.maximum(5.0, (m["bld_ar"] * 0.85 / 900).round())
    m["homes"] = np.select([m["group"].eq("houses"), m["group"].eq("condos"), m["group"].eq("plexes"), m["group"].eq("apartments")],
                           [m["acct"].map(res_homes).fillna(1.0).clip(upper=4), 1.0, m["acct"].map(res_homes).fillna(2.0), flats], 0.0)
    m.loc[m["sc"].eq("A3"), "homes"] = 0.0  # auxiliary buildings
    m.attrs["apartments_from_area"] = int(m["group"].eq("apartments").sum())
    # each account's building area by use (common.FLOOR_USES), so a lot of stacked accounts (a condo tower over its commercial
    # condominiums) shows its mix of floor space: homes by class, commercial by its building's type
    d = m["desc"].str.lower()
    cat = np.select([m["group"].isin(["houses", "condos", "plexes", "apartments"]), d.str.contains("office"), d.str.contains("hotel|motel"),
                     d.str.contains("warehouse|storage|industrial|manufactur|plant") | m["group"].eq("industrial"), d.str.contains("parking|garage"),
                     d.str.contains("retail|store|shop|restaurant|service|bank|auto|food|market|center|mall")],
                    ["f_res", "f_off", "f_hot", "f_ind", "f_par", "f_ret"], "f_oth")
    for k in ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"):
        m[k] = np.where(cat == k, m["bld_ar"], 0.0)
    return m


def lots() -> gpd.GeoDataFrame:
    m = accounts()
    g = gpd.read_file(DIR / "Parcels.gdb", columns=["HCAD_NUM_1"]).to_crs(CRS)
    g["acct"] = g["HCAD_NUM_1"].astype(str).str.strip()
    g = g[g.geometry.notna() & ~g.geometry.is_empty].drop_duplicates("acct")
    have = set(g["acct"])
    tb = pd.read_csv(zipfile.ZipFile(DIR / "Real_acct_owner.zip").open("parcel_tieback.txt"), sep="\t", dtype=str, encoding="latin-1")
    tb["acct"], tb["related_acct"] = tb["acct"].str.strip(), tb["related_acct"].str.strip()
    up = tb[tb["related_acct"].isin(have)].drop_duplicates("acct").set_index("acct")["related_acct"]
    m["parcel"] = np.where(m["acct"].isin(have), m["acct"], m["acct"].map(up))
    m.attrs["unplaced"] = {"accounts": int(m["parcel"].isna().sum()), "tax": float(m.loc[m["parcel"].isna(), "tax"].sum())}
    attrs = dict(m.attrs)
    m = m[m["parcel"].notna()]
    # condominium and other stacked accounts each carry their whole building's outline, drawn again for every account: one lot
    # per outline (centres within 2 m and areas within 1%), as in Atlanta
    ctr = g.geometry.centroid
    g["key"] = ((ctr.x / 2).round().astype("int64").astype(str) + "_" + (ctr.y / 2).round().astype("int64").astype(str) + "_"
                + (np.log(g.geometry.area.clip(lower=1)) * 100).round().astype("int64").astype(str))
    m["key"] = m["parcel"].map(g.set_index("acct")["key"])
    rank = {"exempt": 0, "other": 1, "farm": 2, "vacant": 3, "industrial": 4, "commercial": 5, "houses": 6, "plexes": 7, "condos": 8, "apartments": 9}
    a = m.sort_values("tot_mkt_val", ascending=False).groupby("key").agg(
        tax=("tax", "sum"), value=("tot_mkt_val", "sum"), land=("land_val", "sum"), bld=("bld_val", "sum"), homes=("homes", "sum"), desc=("desc", "first"),
        group=("group", lambda s: max(s, key=lambda x: rank.get(x, 1)) if (s != "exempt").any() else "exempt"),
        **{k: (k, "sum") for k in ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth")})
    shapes = g.drop_duplicates("key").set_index("key")
    p = gpd.GeoDataFrame(a.reset_index(), geometry=shapes.geometry.reindex(a.index).values, crs=CRS)
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    built = p["bld"] > 0
    p.loc[p["group"].isin(["commercial", "industrial"]) & ~built, "group"] = "vacant"
    p.loc[(p["tax"] <= 0) & ~p["group"].isin(["other", "farm", "vacant"]), "group"] = "exempt"
    p["built"] = built
    p.attrs.update(attrs)
    return p


def streets() -> gpd.GeoSeries:
    f = DIR / "tl_roads_48201.zip"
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
    spend = {"streets": STREETS * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TOTAL - STREETS - EVERY_LOT) * 1e6}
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
    meta = {"slug": SLUG, "name": "Houston", "country": "United States", "centre": [29.76, -95.37], "year": 2026, "currency": "USD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups,
               "unplaced": p.attrs.get("unplaced")}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Houston: tax ${summary['tax_total'] / 1e6:,.0f}M on {len(p):,} lots (not placed: {p.attrs['unplaced']['accounts']:,} accounts, "
          f"${p.attrs['unplaced']['tax'] / 1e6:,.1f}M); budget spread ${info['total'] / 1e6:,.0f}M; cost to tax {k:.3f}; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero; homes {p['homes'].sum():,.0f} ({p.attrs.get('apartments_from_area', 0):,} apartment accounts from building area)")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
