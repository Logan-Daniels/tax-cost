"""Calgary: every parcel's 2026 municipal property tax, from the City's 2026 assessment roll (Current Year Property
Assessments, with parcel outlines) and the 2026 Property Tax Bylaw's municipal rates, against the City's 2026
tax-supported operating budget, spread as in DECISIONS.md.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.calgary
"""
from __future__ import annotations

import geopandas as gpd
import pandas as pd
import shapely

from ..common import classify, census_homes, statcan_das, RAW, WEB, grid, groups_table, spread, write_grid, write_json
from ..common import fetch_to

SLUG, CRS = "calgary", 3776  # NAD83 / Alberta 3TM ref merid 114 W, metres
DIR = RAW / SLUG
ROLL = DIR / "assessments_2026.csv"
STREETS_URL = "https://data.calgary.ca/api/geospatial/4dx8-rtm5?method=export&format=GeoJSON"
# Bylaw 9M2026: the municipal levy and rate for each assessment class (the provincial school requisition is left out)
LEVY = {"RE": 1_378_401_552, "NR": 1_141_158_372, "FL": 1_305_110}
RATE = {"RE": 0.0038906, "NR": 0.0179986, "FL": 0.0339557}
# 2026 budget as approved, $ millions: tax-supported expenditures (utilities already out) and how they're spread
TAX_SUPPORTED = 4523
STREETS, EVERY_LOT = 221, 112 + 52 + 403  # Mobility; Parks & Open Spaces, Recreation & Social Programs, contribution to capital
LEFT_OUT = 984  # water, wastewater, stormwater and waste (utility rates and fees)
CLASS = {"houses": "houses", "townhouses": "houses", "apartments": "multi", "commercial": "commercial", "industrial": "industrial",
         "vacant": "vacant", "exempt": "public", "farm": "other", "other": "other"}
LABELS = {"houses": "Detached houses and duplexes", "townhouses": "Townhouses", "apartments": "Apartments and condominiums",
          "commercial": "Commercial", "industrial": "Industrial", "vacant": "Vacant land", "exempt": "Exempt (schools, hospitals, parks, churches, public land)",
          "farm": "Farm land", "other": "Golf courses, railways, clubs and other"}


def exempt(cls: pd.Series, code: pd.Series) -> pd.Series:
    """The roll has no exempt flag: non-residential schools, hospitals, churches, parks, public recreation and utility
    lots (S, P and X codes, and the public utility and park lots), and the residential X codes. Together they come within
    a few billion of the bylaw's non-taxable assessment; the levy is scaled to the bylaw's totals anyway."""
    c = code.fillna("")
    nr = c.str.match(r"^(S|X|P0|P2(?!07)|P3)") | c.isin(["AA02", "AP03", "AP04", "A002"])
    return ((cls == "NR") & nr) | ((cls == "RE") & c.str.startswith("X"))


def zone_text(z: str) -> str:
    """Calgary's land-use districts in words, for classify(): special purpose (S-), industrial (I-) and commercial (C-) districts."""
    z, out = str(z).upper(), []
    for keys, words in ((("S-TUC",), "transportation utility corridor"), (("S-CS",), "city infrastructure utility"),
                        (("S-SPR", "S-R", "S-UN", "S-PR", "S-CRI"), "park recreation"), (("S-CI",), "community institution school"),
                        (("I-H",), "heavy industry"), (("I-E", "I-R"), "light manufacturing"), (("C-O",), "office"),
                        (("C-R", "C-C", "C-N", "C-COR", "CC-COR", "CR20"), "retail")):
        if any(k in z for k in keys):
            out.append(words)
    return " ".join(out)


def group(code: str, ex: bool, cls: str) -> str:
    if ex:
        return "exempt"
    if cls == "FL":
        return "farm"
    if code.startswith(("R0", "R1", "R8")):  # acreages, detached houses and duplexes, manufactured homes
        return "houses"
    if code.startswith(("R4", "R7")):
        return "townhouses"
    if code.startswith(("R2", "R3", "R5", "R6", "R9")) or (cls == "RE" and code.startswith("S4")):  # with seniors' homes
        return "apartments"
    if code.startswith("C"):
        return "commercial"
    if code.startswith("I"):
        return "industrial"
    if code.startswith("A"):
        return "vacant"
    if code.startswith("F"):
        return "farm"
    return "other"


def lots() -> tuple[gpd.GeoDataFrame, dict]:
    a = pd.read_csv(ROLL, low_memory=False)
    a["code"] = a["SUB_PROPERTY_USE"].fillna("").astype(str)
    a["ex"] = exempt(a["ASSESSMENT_CLASS"], a["code"])
    for k, col in (("RE", "RE_ASSESSED_VALUE"), ("NR", "NR_ASSESSED_VALUE"), ("FL", "FL_ASSESSED_VALUE")):
        a[f"tax_{k}"] = pd.to_numeric(a[col], errors="coerce").fillna(0) * RATE[k] * (~a["ex"])
    scale = {k: LEVY[k] / a[f"tax_{k}"].sum() for k in LEVY}  # the bylaw's levy for each class
    a["tax"] = sum(a[f"tax_{k}"] * scale[k] for k in LEVY)
    a["value"] = pd.to_numeric(a["ASSESSED_VALUE"], errors="coerce").fillna(0)
    first = a.drop_duplicates("CPID").set_index("CPID")
    a["built"] = a["YEAR_OF_CONSTRUCTION"].notna()
    by = a.groupby("CPID").agg(tax=("tax", "sum"), value=("value", "sum"), ex=("ex", "all"), built=("built", "any"))
    by["code"], by["cls"] = first["code"], first["ASSESSMENT_CLASS"]
    by["desc"] = first["LAND_USE_DESIGNATION"].fillna("").astype(str).map(zone_text) + " | " + first["code"]
    by["group"] = [group(c, e, k) for c, e, k in zip(by["code"], by["ex"], by["cls"])]
    geom = gpd.GeoSeries(shapely.from_wkt(first["MULTIPOLYGON"].fillna("").replace("", None).values), index=first.index, crs=4326)
    p = gpd.GeoDataFrame(by.join(geom.rename("geometry")), geometry="geometry", crs=4326).to_crs(CRS)
    p = p[p.geometry.notna() & ~p.geometry.is_empty].reset_index()
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p["land"], p["taxed"] = 0.0, p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & ~p["group"].isin(["vacant", "farm"])  # with a building
    info = {"records": int(len(a)), "parcels": int(len(p)), "scale": scale, "exempt_value": float(a.loc[a["ex"], "value"].sum())}
    return p[p.geometry.area > 0].reset_index(drop=True), info


def build() -> None:
    p, roll = lots()
    streets = gpd.read_file(fetch_to(STREETS_URL, DIR / "street_centreline.geojson")).to_crs(CRS)
    if "ownership" in streets.columns:
        streets = streets[~streets["ownership"].astype(str).str.contains("Province|Provincial", case=False, na=False)]
    spend = {"streets": STREETS * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TAX_SUPPORTED - STREETS - EVERY_LOT) * 1e6}
    p["homes"] = census_homes(p, statcan_das("48", CRS))  # 2021 census dwellings by dissemination area (common.census_homes)
    cost, info = spread(p, streets.geometry, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=False)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Calgary", "country": "Canada", "centre": [51.0447, -114.0719], "year": 2026, "currency": "CAD"}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": LEFT_OUT * 1e6, "roll": roll,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Calgary: {roll['records']:,} roll records in {len(p):,} parcels; municipal tax ${p['tax'].sum() / 1e6:,.0f}M "
          f"(class scales {', '.join(f'{c} {v:.3f}' for c, v in roll['scale'].items())}); exempt value ${roll['exempt_value'] / 1e9:,.1f}B; "
          f"budget spread ${info['total'] / 1e6:,.0f}M (streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); "
          f"cost to tax {k:.3f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
