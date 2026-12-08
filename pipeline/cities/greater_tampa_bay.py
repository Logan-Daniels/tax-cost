"""Tampa Bay on one map: Tampa (as on its own map) with every municipality in Pinellas County (St. Petersburg, Clearwater,
Largo and 21 more), each with its own property tax and spending, spread over its own lots and streets and scaled to its
own tax, so each still adds up to zero. Unincorporated Pinellas, Hillsborough's other cities and the counties beyond
are left out.

- Tampa: tampa.py.
- Pinellas's municipalities: the Department of Revenue's 2026 roll (FloridaGIO's statewide layer, fetched county-wide
  with `fl_fetch 62 ALL pinellas <bbox> <tiles>`), lots prepared as florida.py does (condominium units folded in, the
  bay clipped out), each placed in its municipality by the Census Bureau's 2025 place boundaries. Each municipality's
  tax is its parcels' non-school taxable value shared out to its ad valorem revenue (account 311) and its spending by
  account (codes of Florida's Uniform Accounting System) from EDR's tabulations of the 2024 Annual Financial Reports:
  road and street facilities (541) along the streets; parks and recreation, cultural services, special recreation
  facilities and debt service (572, 573, 574, 517) over all lots; general government, public safety, economic
  environment, human services and libraries over taxed lots with buildings; utilities, transit, parking and airports
  left out.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.fl_fetch 62 ALL pinellas -82.86,27.60,-82.54,28.18 14   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.greater_tampa_bay
"""
from __future__ import annotations

import re

import geopandas as gpd
import pandas as pd
import requests
import shapely

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json
from . import florida as F
from . import tampa as T

SLUG, CRS = "greater-tampa-bay", T.CRS
LABELS, CLASS = T.LABELS, T.CLASS
STREET = {541}
EVERY = {572, 573, 574, 517}
TAXED = {511, 512, 513, 514, 515, 516, 519, 521, 522, 523, 524, 525, 526, 527, 528, 529, 551, 552, 553, 554, 559, 561, 562, 563, 564, 569, 571}


def key(s) -> str:
    return re.sub(r"[^a-z]", "", str(s).lower().replace("st.", "saint").replace("st ", "saint "))


def edr(county: str) -> dict:
    """Each municipality's spending by way and its ad valorem revenue, from EDR's 2024 tabulations."""
    ex = pd.read_excel(RAW / "florida" / "2024expendituretotalsbymunicipality.xlsx", "Unadjusted-Total Exp by City", header=None)
    rv = pd.read_excel(RAW / "florida" / "2024revenuetotalsbymunicipality.xlsx", "Unadjusted-Total Rev by City", header=None)
    out = {}
    for c in range(3, ex.shape[1]):
        if str(ex.iat[4, c]).strip() != county:
            continue
        codes = pd.to_numeric(ex.iloc[6:, 1], errors="coerce")
        vals = pd.to_numeric(ex.iloc[6:, c], errors="coerce").fillna(0)
        way = lambda s: float(vals[codes.isin(s)].sum())  # noqa: E731
        name = ex.iat[3, c]
        rc = next((j for j in range(3, rv.shape[1]) if rv.iat[3, j] == name), None)
        adv = 0.0
        if rc is not None:
            rcodes = pd.to_numeric(rv.iloc[6:, 1], errors="coerce")
            adv = float(pd.to_numeric(rv.iloc[6:, rc], errors="coerce").fillna(0)[rcodes == 311].sum())
        out[key(name)] = {"name": name, "streets": way(STREET), "every_lot": way(EVERY), "taxed_lot": way(TAXED), "adv": adv}
    return out


def roads(fips: str) -> gpd.GeoDataFrame:
    f = RAW / "florida" / f"tl_roads_{fips}.zip"
    if not f.exists():
        r = requests.get(f"https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_{fips}_roads.zip", timeout=600, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        f.write_bytes(r.content)
    r = gpd.read_file(f"zip://{f}")
    return r[r["MTFCC"].isin({"S1200", "S1400", "S1730"})].to_crs(CRS)


def clip(rd: gpd.GeoDataFrame, p: gpd.GeoDataFrame) -> gpd.GeoSeries:
    mask = shapely.simplify(p.geometry.buffer(60).union_all(), 20)
    x0, y0, x1, y1 = p.total_bounds
    return gpd.clip(rd.cx[x0 - 100:x1 + 100, y0 - 100:y1 + 100], mask).geometry


def build() -> None:
    members = []
    p = T.lots()
    total = p["tax"].sum()
    members.append(("TPA", "Tampa", p, clip(gpd.GeoDataFrame(geometry=T.streets(), crs=CRS), p), {k: total * v / sum(T.SHARES.values()) for k, v in T.SHARES.items()}))
    fin = edr("Pinellas")
    lots = F.lots(RAW / "pinellas" / "parcels.parquet", CRS, "12103")
    places = gpd.read_file(f"zip://{RAW / 'florida' / 'tl_2025_12_place.zip'}")
    places = places[places["CLASSFP"].astype(str).str.startswith("C")].to_crs(CRS)
    places["k"] = places["NAME"].map(key)
    places = places[places["k"].isin(fin)]
    pts = gpd.GeoDataFrame(geometry=lots.geometry.representative_point(), crs=CRS)
    j = gpd.sjoin(pts, places[["k", "geometry"]], how="left", predicate="within")
    lots["k"] = j[~j.index.duplicated()]["k"].reindex(lots.index)
    print(f"  Pinellas: {len(lots):,} lots, {lots['k'].notna().mean() * 100:.1f}% in a municipality", flush=True)
    rd = roads("12103")
    for k, f in sorted(fin.items(), key=lambda kv: kv[1]["name"]):
        sub = lots[lots["k"] == k].copy()
        if sub.empty or f["adv"] <= 0 or sub["tv"].sum() <= 0:
            print(f"  {f['name']}: no lots or no ad valorem revenue, left out")
            continue
        sub["tax"] = sub["tv"] * f["adv"] / sub["tv"].sum()
        sub.loc[(sub["tax"] <= 0) & ~sub["group"].isin(["other", "vacant"]), "group"] = "exempt"
        members.append((f"PIN-{k[:12]}", f["name"], sub, clip(rd, sub), {w: f[w] for w in ("streets", "every_lot", "taxed_lot")}))
    parts, out = [], []
    for code, name, p, streets, spend in members:
        p = p.reset_index(drop=True)
        p["taxed"] = p["tax"] > 0
        p["served"] = p["taxed"] & p["built"].astype(bool) & (p["group"] != "vacant")
        if sum(spend.values()) <= 0 or not p["taxed"].any():
            continue
        cost, info = spread(p, gpd.GeoSeries(streets, crs=CRS), spend)
        kk = p["tax"].sum() / cost.sum()
        p["cost"] = cost * kk
        p["net"] = p["tax"] - p["cost"]
        p["cls"] = p["group"].map(CLASS).fillna("other")
        p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
        p["mun"] = code
        groups = groups_table(p, LABELS)
        for x in groups:
            x["class"] = CLASS.get(x["key"], "other")
        box = gpd.GeoSeries([p.geometry.union_all().envelope], crs=CRS).to_crs(4326).total_bounds
        out.append({"code": code, "name": name, "tax_total": float(p["tax"].sum()), "lot_ha": float(p.geometry.area.sum() / 1e4), "cost_to_tax": kk,
                    "budget": {**info, **spend}, "groups": groups, "box": [round(float(v), 4) for v in box]})
        parts.append(p[[c for c in ["tax", "cost", "net", "value", "land", "cls", "group", "mun", "geometry", "homes", "sub", "f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"] if c in p]])
        houses = next((x for x in groups if x["key"] == "houses"), {})
        print(f"  {name}: {len(p):,} lots, tax ${p['tax'].sum() / 1e6:,.1f}M; houses {houses.get('ratio') or 0:.2f}; homes {p['homes'].sum():,.0f}", flush=True)
    p = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=CRS)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Tampa Bay", "country": "United States", "centre": [27.88, -82.6], "year": 2026, "currency": "USD", "heights": False,
            "all_label": f"All {len(out)} cities", "member_noun": "City", "members": [{"code": x["code"], "name": x["name"], "box": x["box"]} for x in out]}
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
    print(f"Tampa Bay: {len(out)} cities, {len(p):,} lots, tax ${summary['tax_total'] / 1e6:,.0f}M; {len(g):,} squares, {summary['cells_surplus']:,} above zero")


if __name__ == "__main__":
    build()
