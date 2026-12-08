"""Philadelphia: every property's FY2027 City real estate tax (taxable value × the City's 0.6159% share of the 1.3998%
rate; the rest goes to the School District) from the Office of Property Assessment's file, placed in the Water
Department's parcels (PWD parcels) by its point, against the City's FY2027 General Fund, spread as in DECISIONS.md.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.philadelphia
"""
from __future__ import annotations

import glob
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import classify, census_blocks, census_homes, RAW, TOWER_STOREYS, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "philadelphia", 32618  # WGS 84 / UTM zone 18N
DIR = RAW / SLUG
CITY_RATE = 0.006159  # the City's share of the 1.3998% real estate tax (the School District's is 0.7839%)
STREETS_LAYER = "https://services.arcgis.com/fLeGjb7u4uXqeF9q/arcgis/rest/services/Street_Centerline/FeatureServer/0"
# FY2027 General Fund as adopted, $ millions (the Budget in Brief's General Fund Obligation History, FY2027 adopted
# column): $7,134.0 million in all, less the City's contribution to the School District ($332.1 million); Sanitation
# ($124.8 million) and Sanitation-Disposal ($65.3 million) along the streets; Parks and Recreation ($89.4 million) and the
# Sinking Fund Commission's debt service ($421.9 million) over all lots; the rest over taxed lots with buildings. The
# Streets Department's paving and traffic work is in the Transportation Fund (gasoline and liquid fuels taxes), not the
# General Fund, in FY2027, so it's left out like the other funds. (The FY2026 version counted the Sheriff's $35.5
# million as street spending by mistake: its total sat where the Streets Department's had been expected.)
TOTAL, SCHOOLS = 7133.965, 332.053
STREETS = 124.846 + 65.276
EVERY_LOT = 89.425 + 421.864
GROUPS = {"SINGLE FAMILY": "houses", "MULTI FAMILY": "houses", "GARAGE - RESIDENTIAL": "houses", "APARTMENTS  > 4 UNITS": "apartments",
          "MIXED USE": "mixed", "COMMERCIAL": "commercial", "OFFICES": "commercial", "HOTEL": "commercial", "RETAIL": "commercial",
          "GARAGE - COMMERCIAL": "commercial", "INDUSTRIAL": "industrial", "VACANT LAND": "vacant", "VACANT LAND - RESIDENTIAL": "vacant",
          "VACANT LAND - NON-RESIDENTIAL": "vacant"}
CLASS = {"houses": "houses", "apartments": "multi", "mixed": "commercial", "commercial": "commercial", "industrial": "industrial",
         "vacant": "vacant", "exempt": "public", "other": "other"}
LABELS = {"houses": "Houses (single family and two to four units)", "apartments": "Apartment buildings (more than four units)",
          "mixed": "Mixed use", "commercial": "Commercial, offices and hotels", "industrial": "Industrial", "vacant": "Vacant land",
          "exempt": "Exempt (public, institutional, nonprofit)", "other": "Other"}


def zone_words(z: str) -> str:
    """Philadelphia's zoning districts in the words classify() reads (special purpose districts for the airport, port,
    parks, institutions and stadiums)."""
    z = str(z).upper()
    for key, words in (("SP-AIR", "airport"), ("I-P", "port industrial"), ("SP-PO", "park open space"), ("SP-INS", "institution campus"),
                       ("SP-STA", "stadium"), ("I-3", "heavy industry")):
        if z.startswith(key):
            return words
    if z.startswith(("I-1", "I-2", "IRMX", "ICMX")):
        return "light manufacturing"
    if z.startswith(("CMX", "CA-")):
        return "retail"
    return ""


def arcgis(url: str, dest) -> gpd.GeoDataFrame:
    if not dest.exists():
        feats, off = [], 0
        while True:
            r = requests.get(url + "/query", timeout=300, params={"where": "1=1", "outFields": "*", "outSR": 4326, "f": "geojson",
                                                                  "resultOffset": off, "resultRecordCount": 2000, "orderByFields": "objectid"})
            r.raise_for_status()
            got = r.json().get("features", [])
            feats += got
            if len(got) < 2000:
                break
            off += len(got)
        dest.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return gpd.read_file(dest)


def lots() -> tuple[gpd.GeoDataFrame, dict]:
    o = pd.read_csv(DIR / "opa.csv", low_memory=False)
    for c in ("market_value", "taxable_land", "taxable_building", "exempt_land", "exempt_building"):
        o[c] = pd.to_numeric(o[c], errors="coerce").fillna(0)
    o["tax"] = (o["taxable_land"] + o["taxable_building"]) * CITY_RATE
    o["value"], o["land"] = o["market_value"], o["taxable_land"] + o["exempt_land"]
    o["built"] = pd.to_numeric(o["year_built"], errors="coerce").fillna(0) > 0
    st = pd.read_csv(DIR / "opa_stories.csv", dtype=str)  # OPA's number_stories, fetched on its own
    o["storeys"] = o["parcel_number"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(9).map(dict(zip(st["parcel_number"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(9), pd.to_numeric(st["number_stories"], errors="coerce"))))
    # floor area: OPA's total_livable_area (fetched on its own; recorded for commercial buildings too), square feet to
    # m². OPA keeps no dwelling counts, so Philadelphia has no homes view.
    ar = pd.read_csv(DIR / "opa_area.csv", dtype=str)
    key9 = lambda s: s.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(9)  # noqa: E731
    o["floor"] = key9(o["parcel_number"]).map(dict(zip(key9(ar["parcel_number"]), pd.to_numeric(ar["total_livable_area"], errors="coerce")))).fillna(0) * 0.092903
    # floor space by use (common.FLOOR_USES), record by record (condominium units are records of their own), from OPA's
    # category and building description (opa_bldg.csv, fetched on its own). A mixed-use building's shop is taken to be its
    # ground floor: one storey's share of the floor (by the storeys in its building description; half where it gives none)
    bd = pd.read_csv(DIR / "opa_bldg.csv", dtype=str)
    bd_map = dict(zip(key9(bd["parcel_number"]), (bd["category_code_description"].fillna("") + " | " + bd["building_code_description"].fillna("")).str.upper()))
    w = key9(o["parcel_number"]).map(bd_map).fillna("")
    has = lambda pat: w.str.contains(pat, regex=True)  # noqa: E731
    cat = np.select([has("^VACANT"), has("^(SINGLE FAMILY|MULTI FAMILY|APARTMENTS)"), has("^MIXED USE"), has("^OFFICES") | (has("^COMMERCIAL") & has(r"OFFICE|\bOFF\b")),
                     has("^HOTEL") | (has("^COMMERCIAL") & has("HOTEL|MOTEL")), has("^INDUSTRIAL") | (has("^COMMERCIAL") & has("WAREHOUSE|WHSE|STORAGE")),
                     has("^GARAGE") | (has("^COMMERCIAL") & has(r"GARAGE|PARKING|\bGAR\b")), has("^RETAIL") | (has("^COMMERCIAL") & has(r"STORE|\bSTR\b|RETAIL|RESTAURANT|SHOP|BANK"))],
                    ["", "f_res", "mixed", "f_off", "f_hot", "f_ind", "f_par", "f_ret"], "f_oth")
    storeys_in = pd.to_numeric(w.str.extract(r"(\d+)\s*STY")[0], errors="coerce")
    shop = np.where(storeys_in > 0, 1 / storeys_in.clip(lower=1), 0.5)
    for k in ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"):
        o[k] = np.where(cat == k, o["floor"], 0.0)
    o["f_res"] = np.where(cat == "mixed", o["floor"] * (1 - shop), o["f_res"])
    o["f_ret"] = np.where(cat == "mixed", o["floor"] * shop, o["f_ret"])
    pts = gpd.GeoDataFrame(o, geometry=gpd.points_from_xy(o["lon"], o["lat"]), crs=4326).dropna(subset=["lon", "lat"]).to_crs(CRS)
    parcels = pd.concat([gpd.read_file(f) for f in sorted(glob.glob(str(DIR / "pwd_*.geojson")))], ignore_index=True).to_crs(CRS)
    parcels["geometry"] = parcels.geometry.make_valid().buffer(0)
    parcels = parcels[parcels.geometry.area > 0].reset_index(drop=True)
    hit = gpd.sjoin(pts, parcels[["geometry"]], how="inner", predicate="within")
    hit = hit[~hit.index.duplicated()]
    top_rows = hit.sort_values("market_value", ascending=False).drop_duplicates("index_right").set_index("index_right")
    top = top_rows["cat"]
    by = hit.groupby("index_right").agg(tax=("tax", "sum"), value=("value", "sum"), land=("land", "sum"), built=("built", "any"), storeys=("storeys", "max"),
                                        floor=("floor", "sum"), **{k: (k, "sum") for k in ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth")})
    p = parcels.loc[by.index, ["geometry"]].join(by)
    p["group"] = top.reindex(p.index).map(GROUPS).fillna("other")
    p["desc"] = (top_rows["zoning"] if "zoning" in top_rows else pd.Series("", index=top_rows.index)).reindex(p.index).fillna("").astype(str).map(zone_words)
    p.loc[p["tax"] <= 0, "group"] = "exempt"
    # parcels with no OPA record (rights of way, some public land) count as exempt land
    rest = parcels.drop(index=by.index).assign(tax=0.0, value=0.0, land=0.0, floor=0.0, built=False, group="exempt", desc="",
                                               **{k: 0.0 for k in ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth")})
    p = gpd.GeoDataFrame(pd.concat([p, rest]), geometry="geometry", crs=CRS).reset_index(drop=True)
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & (p["group"] != "vacant")
    info = {"opa_records": int(len(o)), "placed": int(len(hit)), "placed_tax_pct": float(hit["tax"].sum() / o["tax"].sum() * 100),
            "parcels": int(len(parcels)), "opa_tax": float(o["tax"].sum())}
    return p, info


def build() -> None:
    p, roll = lots()
    streets = arcgis(STREETS_LAYER, DIR / "street_centerline.geojson").to_crs(CRS)
    spend = {"streets": STREETS * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TOTAL - SCHOOLS - STREETS - EVERY_LOT) * 1e6}
    p["homes"] = census_homes(p, census_blocks("42", ("101",), CRS))  # 2020 census housing units by block (OPA keeps no dwelling counts)
    cost, info = spread(p, streets.geometry, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=False)  # subgroups; transport and utilities to other
    p.loc[p["cls"].eq("multi") & (p["storeys"].fillna(0) >= TOWER_STOREYS), "cls"] = "tower"  # the map's mid- and high-rise apartments
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Philadelphia", "country": "United States", "centre": [39.9526, -75.1652], "year": 2026, "currency": "USD", "heights": bool((g["u"] == "r").any() or (g["ut"] == "r").any())}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": SCHOOLS * 1e6,
               "left_out_note": "the City's contribution to the School District", "roll": roll,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Philadelphia: {roll['opa_records']:,} OPA records, {roll['placed']:,} placed in parcels ({roll['placed_tax_pct']:.1f}% of the "
          f"${roll['opa_tax'] / 1e6:,.0f}M City tax); {len(p):,} parcels; budget spread ${info['total'] / 1e6:,.0f}M (streets "
          f"{info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
