"""Chicago: every property's share of the City's 2025 property tax levy (paid in 2026), from the Cook County Assessor's
2025 assessed values after the Board of Review (the City's rate is the same everywhere in it, so its tax follows the
equalized value, which is the assessed value times one county-wide factor; homeowner and senior exemptions aren't in
the open data and are left out), on the County's parcel outlines by 10-digit PIN (condominium units share their
building's), against the City's 2026 budget ordinance (local funds, less the airports and the water and sewer funds),
spread as in DECISIONS.md.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.chicago_fetch   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.chicago
"""
from __future__ import annotations

import glob
import json
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import classify, merge_stacked, RAW, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "chicago", 26916  # NAD83 / UTM zone 16N
DIR = RAW / SLUG
STREETS = "https://data.cityofchicago.org/api/geospatial/pr57-gg9e?method=export&format=GeoJSON"  # street centre lines
# the City's property tax for tax year 2025 (billed in 2026), from the Cook County Clerk's Abstract of Valuations, Levies, Tax
# Rates and Tax Extensions (the agency extension by class report): the City of Chicago's corporate extension, $1,675,865,107,
# and its library fund's, $130,792,507, together $1,806.7 million; it splits them residential 65.8%, commercial 31.2%,
# industrial 2.8% (apartment buildings of seven units or more are commercial there)
CITY_TAX = 1_806.66e6
# 2026 budget ordinance (data.cityofchicago.org 6694-f78c), local funds less O'Hare, Midway, Water and Sewer:
# $10,924 million; Streets and Sanitation and Transportation along the streets; the Bond Redemption and Interest
# Series Fund over all lots (the Park District, the schools, transit and the water reclamation district levy their own
# taxes); the rest, pensions included, over taxed lots with buildings
TOTAL, STREETS_COST, EVERY_LOT = 10_924.0, 344.0 + 240.0, 430.0
CLASS = {"houses": "houses", "flats": "multi", "apartments": "multi", "condos": "multi", "commercial": "commercial",
         "industrial": "industrial", "vacant": "vacant", "exempt": "public", "other": "other"}
LABELS = {"houses": "Houses and townhouses", "flats": "Two- to six-flats", "apartments": "Apartment buildings (seven or more units)",
          "condos": "Condominiums", "commercial": "Commercial and offices", "industrial": "Industrial", "vacant": "Vacant land",
          "exempt": "Exempt (public, institutional, nonprofit)", "other": "Other"}
INDUSTRIAL = {"550", "580", "581", "583", "587", "589", "593", "663", "670", "671", "673", "680", "681", "683", "687", "689", "693"}


def cook_words(cls) -> str:
    """Cook County's property classes in the words classify() reads (the Assessor's class definitions)."""
    c = re.sub(r"\D", "", str(cls))[:3]
    return {"517": "retail store", "522": "parking garage", "523": "gas station", "526": "greenhouse", "527": "theatre", "528": "bank office",
            "529": "motel", "530": "supermarket", "531": "shopping center", "532": "bowling", "535": "golf", "591": "office", "592": "retail store"
            }.get(c, "nonprofit institution" if c[:1] == "4" else "")


FLOOR_KEYS = ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth")


def floor_uses() -> pd.DataFrame:
    """Each pin10's floor space by use (common.FLOOR_USES, square feet), from the Assessor's open data (cook_floor_fetch):
    houses' and small apartment buildings' building area as homes; condominium units as homes and their parking spaces as
    parking (common areas left out); commercial properties by their use (offices, retail, hotels, industrial and self
    storage, parking garages), apartment buildings' approximate commercial area as shops and their parking area as parking,
    each record credited to its key PIN's pin10."""
    d = RAW / "chicago" / "floor"
    if not (d / "commercial.parquet").exists():
        return pd.DataFrame(columns=list(FLOOR_KEYS))
    res, con, com = (pd.read_parquet(d / f"{n}.parquet") for n in ("residential", "condos", "commercial"))
    num = lambda s: pd.to_numeric(s, errors="coerce").fillna(0.0)  # noqa: E731
    p10 = lambda s: s.astype(str).str.replace(r"\D", "", regex=True).str[:10]  # noqa: E731
    flag = lambda s: s.astype(str).str.lower().isin(["true", "1", "y", "yes"])  # noqa: E731
    out = [pd.DataFrame({"pin10": p10(res["pin"]), "f_res": num(res["char_bldg_sf"])})]
    park, common, a = flag(con["is_parking_space"]), flag(con["is_common_area"]), num(con["char_unit_sf"])
    out.append(pd.DataFrame({"pin10": p10(con["pin10"].fillna(con["pin"])), "f_res": np.where(~park & ~common, a, 0.0), "f_par": np.where(park, a, 0.0)}))
    col = lambda c: num(com[c]) if c in com else pd.Series(0.0, index=com.index)  # noqa: E731 - the open data leaves out columns empty in every row
    gba, bsf = col("gross_building_area"), col("bldgsf")
    area = gba.where(gba > 0, bsf)
    comm, parksf = col("aprx_comm_sf"), col("parkingsf")
    use = (com["sheet"].fillna("") + " " + com["property_type_use"].fillna("")).str.upper()
    has = lambda pat: use.str.contains(pat, regex=True)  # noqa: E731
    cat = np.select([has("MULTIFAMILY"), has("OFFICE"), has("HOTEL"), has("INDUSTRIAL|SELF STORAGE|WAREHOUSE"), has("PARKING GARAGE"),
                     has("RETAIL|517|GASSTATION|RESTAURANT|BANK|BAR")], ["apt", "f_off", "f_hot", "f_ind", "f_par", "f_ret"], "f_oth")
    rest = (area - parksf).clip(lower=0)
    rec = {k: np.where(cat == k, rest, 0.0) for k in FLOOR_KEYS}
    rec["f_res"] = np.where(cat == "apt", (rest - comm).clip(lower=0), rec["f_res"])
    rec["f_ret"] = rec["f_ret"] + np.where(cat == "apt", comm, 0.0)
    rec["f_par"] = rec["f_par"] + np.where(cat == "f_par", 0.0, parksf)
    out.append(pd.DataFrame({"pin10": p10(com["keypin"]), **rec}))
    return pd.concat(out, ignore_index=True).fillna(0.0).groupby("pin10")[list(FLOOR_KEYS)].sum()


def group(cls: str) -> str:
    c = str(cls or "").strip().upper()
    if c == "EX" or c.startswith("4"):
        return "exempt"
    if c in ("299", "399"):
        return "condos"
    if c in ("211", "212"):
        return "flats"
    if c.startswith("2") and c not in ("241",):
        return "houses"
    if c.startswith(("3", "9")):
        return "apartments"
    if c in INDUSTRIAL or c.startswith(("6", "8")):
        return "industrial"
    if c.startswith(("5", "7")):
        return "commercial"
    if c.startswith("1") or c == "241":
        return "vacant"
    return "other"


def lots() -> tuple[gpd.GeoDataFrame, dict]:
    uni = pd.read_csv(DIR / "universe.csv", dtype=str)
    val = pd.read_csv(DIR / "values_2025.csv", dtype=str)
    exempt = set(pd.read_csv(DIR / "exempt_2025.csv", dtype=str)["pin"])
    u = uni.merge(val[["pin", "board_land", "board_bldg", "board_tot", "certified_tot"]], on="pin", how="left")
    u["av"] = pd.to_numeric(u["board_tot"], errors="coerce").fillna(pd.to_numeric(u["certified_tot"], errors="coerce")).fillna(0)
    u.loc[u["pin"].isin(exempt) | u["class"].astype(str).str.upper().eq("EX"), "av"] = 0
    u["land"] = pd.to_numeric(u["board_land"], errors="coerce").fillna(0)
    u["built"] = pd.to_numeric(u["board_bldg"], errors="coerce").fillna(0) > 0
    u["group"] = u["class"].map(group)
    u["desc"] = u["class"].map(cook_words)
    u["tall"] = u["class"].astype(str).str.replace("-", "").str.strip().eq("391")  # apartment buildings over three storeys, seven units or more
    by = u.groupby("pin10").agg(desc=("desc", "first"), av=("av", "sum"), land=("land", "sum"), built=("built", "any"), tall=("tall", "any"),
                                group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    by = by.join(floor_uses(), how="left")
    for k in FLOOR_KEYS:
        by[k] = by[k].fillna(0.0)
    from .cook_homes import homes_by_pin10
    by["homes"] = pd.Series(by.index.map(homes_by_pin10()), index=by.index).fillna(0.0)  # dwelling units (cook_homes.py)
    shapes = pd.concat([gpd.read_parquet(f) for f in sorted(glob.glob(str(DIR / "parcels" / "part_*.parquet")))], ignore_index=True)
    shapes = gpd.GeoDataFrame(shapes, geometry="geometry", crs=4326).dissolve(by="Pin10").to_crs(CRS)
    p = shapes.join(by, how="left").fillna({"av": 0.0, "land": 0.0, "homes": 0.0, "built": False, "tall": False, "group": "exempt", "desc": "", **{k: 0.0 for k in FLOOR_KEYS}}).reset_index(drop=True)
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    p, folded = merge_stacked(p, {"av": "sum", "land": "sum", "homes": "sum", "built": "any", "tall": "any", "group": "first", "desc": "first",
                                  **{k: "sum" for k in FLOOR_KEYS}}, order="av")  # air-rights and divided parcels on one outline
    print(f"  stacked outlines merged: {folded:,} copies")
    p["tax"] = p["av"] * CITY_TAX / p["av"].sum()
    p["value"] = p["av"]  # assessed value (10% of market for homes, 25% for business)
    p.loc[p["tax"] <= 0, "group"] = "exempt"
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"].astype(bool) & (p["group"] != "vacant")
    placed = float(by.loc[by.index.isin(shapes.index), "av"].sum() / by["av"].sum() * 100)
    return p, {"pins": int(len(u)), "parcels": int(len(p)), "placed_av_pct": placed, "assessed_value": float(u["av"].sum())}


def streets() -> gpd.GeoSeries:
    f = DIR / "streets.geojson"
    if not f.exists():
        r = requests.get(STREETS, timeout=900)
        r.raise_for_status()
        f.write_bytes(r.content)
    s = gpd.read_file(f).to_crs(CRS)
    for col in ("class", "CLASS"):  # expressways (class 1) and their ramps (9) are the state's; 99 is O'Hare's runways and
        if col in s.columns:        # taxiways, haul and tank-farm roads; RIV is the rivers and canals
            s = s[~s[col].astype(str).isin(["1", "9", "99", "RIV"])]
    name = next((c for c in ("street_nam", "STREET_NAM") if c in s.columns), None)
    if name:  # the Riverwalk is a promenade, not a street
        s = s[~s[name].astype(str).str.contains("RIVERWALK", case=False, na=False)]
    return s.geometry


def build() -> None:
    p, roll = lots()
    spend = {"streets": STREETS_COST * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TOTAL - STREETS_COST - EVERY_LOT) * 1e6}
    cost, info = spread(p, streets(), spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
    p.loc[p["cls"].eq("multi") & p["tall"].astype(bool), "cls"] = "tower"  # the map's mid- and high-rise apartments: class 391
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Chicago", "country": "United States", "centre": [41.8781, -87.6298], "year": 2026, "currency": "USD", "heights": bool((g["u"] == "r").any() or (g["ut"] == "r").any())}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "left_out_note": "the airports and the water and sewer funds; the schools, parks and transit levy their own taxes", "roll": roll,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Chicago: {roll['pins']:,} PINs on {len(p):,} parcels ({roll['placed_av_pct']:.1f}% of assessed value placed); City tax "
          f"${p['tax'].sum() / 1e6:,.0f}M; budget spread ${info['total'] / 1e6:,.0f}M (streets {info['street_km']:,.0f} km, "
          f"{info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
