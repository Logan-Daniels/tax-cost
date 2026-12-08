"""Greater Seattle on one map: King County's 38 cities and towns, each with its own 2025 property tax and its own 2025
spending, from its annual filing with the Washington State Auditor (the Financial Intelligence Tool's Schedule 1,
fetched by king_fit.py), spread over its own lots and streets and scaled to its own tax, so each still adds up to zero;
the squares share one grid, each marked with the city covering most of its lot area.

Lots are King County's parcels with the Assessor's condominium accounts, as in seattle.py; a parcel belongs to the city
whose levy it pays (LEVY_JURIS). Washington's constitution requires one rate for all property, so each city's tax
follows taxable value. Spending: governmental funds only (the general fund, special revenue, debt service and capital
project funds; utilities and other enterprises are proprietary funds and left out, as elsewhere), by BARS function:
transportation (540) and the governmental funds' utilities (530) along the streets; culture and recreation (570) and
debt service (591, 592) over all lots; general government, public safety, the natural and economic environment and
social services (510, 520, 550, 560) over taxed lots with buildings. Capital outlays (594, 595) are left out, as the
other cities' operating budgets leave them out. Streets are King County's street centre lines (freeways left out), clipped to each city's lots.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.king_fit          # once, the filings
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.greater_seattle
"""
from __future__ import annotations

import json
import time

import geopandas as gpd
import pandas as pd
import requests
import shapely

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json
from . import seattle as S

SLUG, CRS = "greater-seattle", 32610  # WGS 84 / UTM zone 10N, as for Seattle
DIR = RAW / "king"
ROADS = "primary|secondary|tertiary|unclassified|residential|living_street|service"
JURIS = {"SeaTac": "SeaTac", "Beaux Arts Village": "BEAUX ARTS"}  # the parcel layer's spelling where it isn't the name in capitals


def acct() -> pd.DataFrame:
    a = pd.read_csv(S.DIR / "rpacct" / "EXTR_RPAcct_NoName.csv", dtype=str, encoding="latin-1",
                    usecols=["Major", "Minor", "BillYr", "ApprLandVal", "ApprImpsVal", "TaxableLandVal", "TaxableImpsVal"])
    for c in ("ApprLandVal", "ApprImpsVal", "TaxableLandVal", "TaxableImpsVal"):
        a[c] = pd.to_numeric(a[c], errors="coerce").fillna(0)
    return a.groupby("Major").agg(taxable=("TaxableLandVal", "sum"), imps=("TaxableImpsVal", "sum"), land=("ApprLandVal", "sum"), appr=("ApprImpsVal", "sum"))


def lots(p: gpd.GeoDataFrame, tax_total: float, by_major: pd.DataFrame) -> gpd.GeoDataFrame:
    """As seattle.lots: taxable values, condominium buildings given their units' accounts, groups, the tax by taxable value."""
    p = p.to_crs(CRS).copy()
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    p["taxable"], p["value"], p["land"] = num("TAX_LNDVAL") + num("TAX_IMPR"), num("APPRLNDVAL") + num("APPR_IMPR"), num("APPRLNDVAL")
    p["built"] = num("APPR_IMPR") > 0
    condo = p["PROPTYPE"].astype(str).str.upper().eq("K")
    major = p["MAJOR"].astype(str).str.zfill(6)
    first = condo & ~major.duplicated()
    m = by_major.reindex(major[first])
    p.loc[first, "taxable"] = (m["taxable"] + m["imps"]).fillna(0).values
    p.loc[first, "value"] = (m["land"] + m["appr"]).fillna(0).values
    p.loc[first, "land"] = m["land"].fillna(0).values
    p.loc[first, "built"] = True
    p.loc[condo & ~first, ["taxable", "value", "land"]] = 0.0
    p["homes"], p["floor"] = S.density(p, first)
    p = p.join(S.floor_uses(p, first))  # floor space by use, as in seattle.py
    p["group"] = [S.group(t, u) for t, u in zip(p["PROPTYPE"], p["PREUSE_DESC"])]
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    p["tax"] = p["taxable"] * tax_total / p["taxable"].sum()
    p.loc[p["tax"] <= 0, "group"] = "exempt"
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & (p["group"] != "vacant")
    return p


STREETS = "https://services.arcgis.com/Ej0PsM5Aw677QF1W/arcgis/rest/services/ST_ADDRESS_LINE_108/FeatureServer/0/query"


def county_streets() -> gpd.GeoDataFrame:
    """King County's street centre lines (the Street Address layer, every public street with its address ranges), all
    but the freeways (KC_FCC 'F', the state's), fetched once for the whole county."""
    f = DIR / "kc_streets.parquet"
    if f.exists():
        return gpd.read_parquet(f)
    where = "KC_FCC IS NULL OR KC_FCC <> 'F'"
    total = requests.get(STREETS, timeout=120, params={"where": where, "returnCountOnly": "true", "f": "json"}).json()["count"]

    def get(off):
        for attempt in range(8):
            try:
                r = requests.get(STREETS, timeout=300, params={"where": where, "outFields": "KC_FCC", "outSR": 4326, "f": "geojson",
                                                               "orderByFields": "OBJECTID", "resultOffset": off, "resultRecordCount": 1000})
                r.raise_for_status()
                got = r.json().get("features")
                if got is None:
                    raise ValueError("no features")
                return got
            except (requests.RequestException, ValueError):
                time.sleep(5 * (attempt + 1))
        raise SystemExit(f"street segments failed at offset {off}")

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as ex:
        feats = [x for got in ex.map(get, range(0, total, 1000)) for x in got]
    g = gpd.GeoDataFrame.from_features(feats, crs=4326).to_crs(CRS)
    g.to_parquet(f)
    print(f"King County streets: {len(g):,} segments (freeways left out)")
    return g


def streets(roads: gpd.GeoDataFrame, p: gpd.GeoDataFrame) -> gpd.GeoSeries:
    """The county's streets within the city's own lots (buffered 60 m)."""
    mask = shapely.simplify(p.geometry.buffer(60).union_all(), 20)
    box = roads.cx[p.total_bounds[0] - 100:p.total_bounds[2] + 100, p.total_bounds[1] - 100:p.total_bounds[3] + 100]
    return gpd.clip(box, mask).geometry


def build() -> None:
    fit = json.loads((DIR / "fit_summary_2025.json").read_text())
    others = gpd.read_parquet(DIR / "parcels_other_cities.parquet")
    by_major = acct()
    roads = county_streets()
    parts, members = [], []
    for code, c in sorted(fit.items(), key=lambda kv: (kv[1]["name"] != "City of Seattle", kv[1]["name"])):
        name = c["name"].replace("City of ", "").replace("Town of ", "")
        juris = JURIS.get(name, name.upper())
        raw = S.fetch() if name == "Seattle" else others[others["LEVY_JURIS"] == juris]
        if raw.empty or not c.get("property_tax"):
            print(f"  {name}: left out ({len(raw)} parcels, property tax {c.get('property_tax')})")
            continue
        p = lots(raw, c["property_tax"], by_major)
        sp = c["spend"]
        spend = {"streets": sp.get("540", 0) + max(sp.get("530", 0), 0), "every_lot": sp.get("570", 0) + c["debt"]}
        spend["taxed_lot"] = sum(sp.values()) + c["debt"] - spend["streets"] - spend["every_lot"]
        cost, info = spread(p, streets(roads, p), spend)
        k = p["tax"].sum() / cost.sum()
        p["cost"] = cost * k
        p["net"] = p["tax"] - p["cost"]
        p["cls"] = p["group"].map(S.CLASS).fillna("other")
        p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
        p["mun"] = code
        groups = groups_table(p, S.LABELS)
        for r in groups:
            r["class"] = S.CLASS.get(r["key"], "other")
        box = gpd.GeoSeries([p.geometry.union_all().envelope], crs=CRS).to_crs(4326).total_bounds
        members.append({"code": code, "name": name, "tax_total": float(p["tax"].sum()), "lot_ha": float(p.geometry.area.sum() / 1e4), "cost_to_tax": k,
                        "budget": {**info, "spend_by_function": sp, "debt": c["debt"]}, "groups": groups, "box": [round(float(v), 4) for v in box]})
        parts.append(p[[c for c in ["tax", "cost", "net", "value", "land", "cls", "group", "mun", "geometry", "homes", "floor", "sub", "f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"] if c in p]])
        houses = next((r for r in groups if r["key"] == "houses"), {})
        print(f"  {name}: {len(p):,} lots, tax ${p['tax'].sum() / 1e6:,.1f}M, spending ${info['total'] / 1e6:,.1f}M "
              f"({info['placed_pct']:.0f}% of street points placed); houses {houses.get('ratio') or 0:.2f}")
    p = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=CRS)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Greater Seattle", "country": "United States", "centre": [47.55, -122.25], "year": 2025, "currency": "USD", "heights": False,
            "all_label": f"All {len(members)} cities and towns", "member_noun": "City",
            "members": [{"code": m["code"], "name": m["name"], "box": m["box"]} for m in members]}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, S.LABELS)
    for r in groups:
        r["class"] = S.CLASS.get(r["key"], "other")
    total = sum(m["budget"]["total"] for m in members)
    summary = {**{k: v for k, v in meta.items() if k != "members"}, "region": True, "members": members, "tax_total": float(p["tax"].sum()),
               "budget": {"total": float(total)}, "cost_to_tax": float(p["tax"].sum() / total), "left_out": 0.0, "lot_ha": float(p.geometry.area.sum() / 1e4),
               "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()), "cells_deficit": int((g.net < 0).sum()),
               "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Greater Seattle: {len(members)} cities, {len(p):,} lots, tax ${summary['tax_total'] / 1e6:,.0f}M; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")


if __name__ == "__main__":
    build()
