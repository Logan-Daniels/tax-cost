"""Columbus: every parcel's City of Columbus property tax for tax year 2025 (collected in 2026) against the City's 2026
General Fund, spread as in DECISIONS.md.

Franklin County's auditor publishes each parcel's tax split among the authorities it is paid to (TaxDistribution, in
the auditor's outside-user files); the City's column is the City's own levy, so no rates or Ohio's reduction factors
need computing. On a parcel in a tax increment financing district, the service payment stands in for every authority's tax
on its TIF value (TifCity, $66.8M in 2025, pays for the districts' infrastructure); the City's own levy on that value
(2.748 mills for homes, after the state's rollbacks, 3.14 for the rest, as measured on parcels without TIF) counts as
its City tax, not the whole payment. Only the City's Franklin County part is mapped.

Costs: the 2026 General Fund by department ($1,256.9M, the budget book's General Fund summary). Refuse collection is
in the General Fund and goes along the streets; recreation and parks over every lot; the rest (police, fire, the
courts, health, development, neighbourhoods and the offices) over taxed lots with buildings. The streets themselves are
kept from the Street Construction, Maintenance and Repair fund (state fuel tax and vehicle fees) and the City's debt
from income tax set aside for it, both outside the General Fund and left out, as are the utilities.

Lots: the auditor's parcel polygons, with condominium units stacked on their building's outline (summed). Homes: one
per house, condominium unit or mobile home, two or three per two- and three-family dwelling, and for apartment
buildings one per 900 square feet of 85% of their floor area (the appraisal's building sections), kept within the
range their land-use code gives.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.columbus
"""
from __future__ import annotations

import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "columbus", 32617  # WGS 84 / UTM zone 17N
DIR = RAW / SLUG
GF_TOTAL, REFUSE, PARKS = 1256.877066, 32.265355 + 0.499734, 58.757388  # $M
STREETS, EVERY_LOT = REFUSE, PARKS
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_39049_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
LABELS = {"houses": "Houses", "plexes": "Two- and three-family homes", "condos": "Condominiums", "apartments": "Apartment buildings", "commercial": "Commercial",
          "industrial": "Industrial", "exempt": "Exempt and public land", "vacant": "Vacant land", "farm": "Farms", "other": "Rights of way, utilities and other"}
CLASS = {"houses": "houses", "plexes": "multi", "condos": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial",
         "exempt": "public", "vacant": "vacant", "farm": "other", "other": "other"}
APT_RANGE = {"APARTMENTS 4-19": (4, 19), "APARTMENTS 20-39": (20, 39), "APARTMENTS 40": (40, 5000)}


def group_of(luc: pd.Series, desc: pd.Series) -> pd.Series:
    d = desc.fillna("").str.upper()
    n = pd.to_numeric(luc, errors="coerce").fillna(0)
    g = np.select([d.str.contains("RIGHT OF WAY") | (n // 100 == 8), n // 100 == 6, d.str.contains("VACANT"), d.str.startswith("APARTMENTS"),
                   d.str.contains("CONDO") & (n // 100 == 5), d.str.contains("TWO FAMILY|THREE FAMILY"), n // 100 == 5, n // 100 == 3, n // 100 == 4,
                   n // 100 == 1],
                  ["other", "exempt", "vacant", "apartments", "condos", "plexes", "houses", "industrial", "commercial", "farm"], "other")
    return pd.Series(g, index=luc.index)


def parcels() -> pd.DataFrame:
    z = zipfile.ZipFile(DIR / "tax_accounting.zip")
    p = pd.read_csv(z.open("Parcel.txt"), sep="\t", dtype=str, encoding="utf-8-sig",
                    usecols=["PARCEL ID", "TaxYear", "LUC", "LUCDesc", "City", "IsHomestead", "ExemptStatus"])  # no owner fields
    p = p[p["City"].fillna("").str.upper().eq("COLUMBUS CITY")].copy()
    p["k"] = p["PARCEL ID"].str.replace("-", "", regex=False)
    # the file repeats some parcels (a 2026 row beside the 2025 one, and exact repeats): one row each, 2025 first, as the
    # tax distribution is for 2025
    p = p.sort_values("TaxYear").drop_duplicates("k", keep="first")
    d = pd.read_csv(z.open("TaxDistribution.txt"), sep="\t", dtype={"Parcel Id": str}, encoding="utf-8-sig", usecols=["Parcel Id", "TaxYear", "City"])
    d = d.rename(columns={"City": "city_tax"})
    d["k"] = d["Parcel Id"].str.replace("-", "", regex=False)
    d = d.sort_values("TaxYear").drop_duplicates("k", keep="last")
    p = p.merge(d[["k", "city_tax"]], on="k", how="left")
    p["tax"] = pd.to_numeric(p["city_tax"], errors="coerce").fillna(0.0).clip(lower=0)
    v = pd.read_csv(z.open("Value.txt"), sep="\t", dtype=str, encoding="utf-8-sig")
    v["k"] = v["Parcel Id"].str.replace("-", "", regex=False)
    for c in ("MarketLand", "MarketImpr"):
        v[c] = pd.to_numeric(v[c], errors="coerce").fillna(0.0)
    base = v[v["ValueType"].str.upper().eq("BASE")].drop_duplicates("k").set_index("k")
    allv = v.groupby("k")[["MarketLand", "MarketImpr"]].sum()
    # TIF parcels pay a service payment in place of every authority's tax on their TIF value; the City's levy on that value
    # (2.748 mills for homes, after the state's 10% and 2.5% rollbacks; 3.14 for the rest: measured on the parcels without TIF)
    # counts as their City tax, not the whole payment, which also stands in for the schools' and county's levies
    for c in ("TaxableLand", "TaxableImpr"):
        v[c] = pd.to_numeric(v[c], errors="coerce").fillna(0.0)
    tif = v[v["ValueType"].str.upper().eq("TIF")].assign(t=lambda x: x["TaxableLand"] + x["TaxableImpr"]).groupby("k")["t"].sum()
    p["tif_value"] = p["k"].map(tif).fillna(0.0)
    p["land"] = p["k"].map(allv["MarketLand"]).fillna(0.0)
    p["impr"] = p["k"].map(allv["MarketImpr"]).fillna(0.0)
    p["value"] = p["land"] + p["impr"]
    # an abated or TIF parcel's own code (7xx) says so; its base value's code says what it is
    luc = p["LUC"].where(~p["LUC"].fillna("").str.startswith("7"), p["k"].map(base["LUC"]))
    desc = p["LUCDesc"].where(~p["LUC"].fillna("").str.startswith("7"), p["k"].map(base["LUCDesc"]))
    p["group"] = group_of(luc.fillna(p["LUC"]), desc.fillna(p["LUCDesc"]))
    p["desc"] = desc.fillna(p["LUCDesc"]).fillna("").str.upper()
    # homes
    a = zipfile.ZipFile(DIR / "appraisal.zip")
    b = pd.read_csv(a.open("Build.txt"), sep="\t", dtype=str, encoding="utf-8-sig", usecols=["PARCEL ID", "NUMIDENT", "FLRFROM", "FLRTO", "AREA"])
    for c in ("NUMIDENT", "FLRFROM", "FLRTO", "AREA"):
        b[c] = pd.to_numeric(b[c], errors="coerce").fillna(0.0)
    floors = (b["FLRTO"] - b["FLRFROM"] + 1).clip(lower=1)
    b["floor"] = b["AREA"] * floors * b["NUMIDENT"].clip(lower=1)
    b["k"] = b["PARCEL ID"].str.replace("-", "", regex=False)
    floor = b.groupby("k")["floor"].sum()
    est = (p["k"].map(floor).fillna(0.0) * 0.85 / 900).round()
    lo = pd.Series(4.0, index=p.index); hi = pd.Series(5000.0, index=p.index)
    for word, (a0, a1) in APT_RANGE.items():
        m = p["desc"].str.startswith(word)
        lo[m], hi[m] = a0, a1
    flats = est.clip(lower=lo, upper=hi)
    p["homes"] = np.select([p["group"].eq("houses"), p["desc"].str.contains("TWO FAMILY"), p["desc"].str.contains("THREE FAMILY"),
                            p["group"].eq("condos") & ~p["desc"].str.contains("GARAGE|PARKING|OFFICE|STORAGE"), p["group"].eq("apartments")],
                           [1.0, 2.0, 3.0, 1.0, flats], 0.0)
    p.loc[p["group"].eq("houses") & (p["impr"] <= 0), ["group", "homes"]] = ["vacant", 0.0]
    homes_class = p["group"].isin(["houses", "plexes", "condos"])
    p["tif_tax"] = p["tif_value"] * np.where(homes_class, 2.748e-3, 3.14e-3)
    p["tax"] = p["tax"] + p["tif_tax"]
    return p


def lots() -> gpd.GeoDataFrame:
    p = parcels()
    g = gpd.read_file(f"zip://{DIR / 'parcel_polygons.zip'}").to_crs(CRS)
    g["k10"] = g["PARCELID"].astype(str).str.replace("-", "", regex=False).str[:9]
    p["k10"] = p["k"].str[:9]
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    # condominium units stacked on their building's outline: one lot per outline (centres within 2 m, areas within 1%)
    ctr = g.geometry.centroid
    g["key"] = ((ctr.x / 2).round().astype("int64").astype(str) + "_" + (ctr.y / 2).round().astype("int64").astype(str) + "_"
                + (np.log(g.geometry.area.clip(lower=1)) * 100).round().astype("int64").astype(str))
    where = g.drop_duplicates("k10").set_index("k10")["key"]
    p["key"] = p["k10"].map(where)
    unplaced = p["key"].isna()
    rank = {"exempt": 0, "other": 1, "farm": 2, "vacant": 3, "industrial": 4, "commercial": 5, "houses": 6, "plexes": 7, "condos": 8, "apartments": 9}
    a = p[~unplaced].groupby("key").agg(tax=("tax", "sum"), value=("value", "sum"), land=("land", "sum"), impr=("impr", "sum"), homes=("homes", "sum"),
                                         desc=("desc", "first"),
                                         group=("group", lambda s: max(s, key=lambda x: rank.get(x, 1))))
    out = gpd.GeoDataFrame(a.reset_index(), geometry=g.drop_duplicates("key").set_index("key").geometry.reindex(a.index).values, crs=CRS)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    out = out[out.geometry.area > 0].reset_index(drop=True)
    out.loc[(out["tax"] <= 0) & ~out["group"].isin(["other", "vacant", "farm"]), "group"] = "exempt"
    out.attrs["unplaced"] = {"parcels": int(unplaced.sum()), "tax": float(p.loc[unplaced, "tax"].sum())}
    out.attrs["tax_all"] = float(p["tax"].sum())
    return out


def streets() -> gpd.GeoSeries:
    f = DIR / "tl_roads_39049.zip"
    if not f.exists():
        r = requests.get(TIGER, timeout=600, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        f.write_bytes(r.content)
    r = gpd.read_file(f"zip://{f}")
    return r[r["MTFCC"].isin(KEEP)].to_crs(CRS).geometry


def build() -> None:
    p = lots()
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & (p["impr"] > 0) & ~p["group"].isin(["vacant", "farm"])
    spend = {"streets": STREETS * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (GF_TOTAL - STREETS - EVERY_LOT) * 1e6}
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
    meta = {"slug": SLUG, "name": "Columbus", "country": "United States", "centre": [39.98, -82.99], "year": 2025, "currency": "USD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups,
               "unplaced": p.attrs["unplaced"]}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Columbus: tax ${summary['tax_total'] / 1e6:,.1f}M of ${p.attrs['tax_all'] / 1e6:,.1f}M on {len(p):,} lots (unplaced {p.attrs['unplaced']['parcels']:,} parcels, "
          f"${p.attrs['unplaced']['tax'] / 1e6:,.2f}M); budget spread ${info['total'] / 1e6:,.0f}M (streets {info['street_km']:,.0f} km); cost to tax {k:.3f}; "
          f"{len(g):,} squares, {summary['cells_surplus']:,} above zero; homes {p['homes'].sum():,.0f}")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.2f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
