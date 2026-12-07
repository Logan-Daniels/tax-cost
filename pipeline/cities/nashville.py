"""Nashville: every parcel's share of Metro Nashville's FY2027 property tax for its own services (the schools' part of the
rate left out), against Metro's FY2027 operating budget by function, spread as in DECISIONS.md.

Metro Nashville and Davidson County are one government. The FY2027 rate is $2.782 per $100 of assessed value countywide
(the General Services District) and $2.814 in the Urban Services District, the old city and its extensions, which
gets more services. The budget ordinance (BL2026-1377, Schedule A) splits the current year's real property tax by fund:
GSD General Fund $983.0M, GSD Debt Service $260.3M, Schools $630.7M, Schools Debt $71.9M, USD General $3.8M, USD Debt
$13.7M; Metro's own share, the schools' left out, is $1,260.8M, and each parcel's tax is its assessed value times the
non-school part of its district's rate, scaled to that. Tennessee assesses residential property (at most two rental
units) and farms at 25% of appraised value and commercial and industrial property at 40%, so apartment buildings of
three units or more are assessed like businesses. The six satellite cities (Belle Meade, Berry Hill, Forest Hills,
Goodlettsville, Oak Hill, Ridgetop) are in the GSD; their own city taxes are left out.

Costs: the FY2027 appropriations by function (the budget ordinance's summary, GSD and USD): infrastructure and
transportation along the streets; recreation, culture and conservation, and Metro's own debt service (the schools'
left out), over all lots; the rest (general government, fiscal administration, justice, police and the jail, fire,
regulation and inspection, social services, health and hospitals, the library) over taxed lots with buildings. The
School Operating Fund and the schools' debt service are left out, as schools are everywhere.

Parcels: Metro's parcel layer with the Assessor of Property's appraisals; condominium units, stacked on their
building, are summed onto it. Homes come from the 2020 census blocks. Exempt status isn't in the open data, so it's
read from the land use (churches, schools and colleges, Metro, state and federal property, parks, cemeteries,
charities).

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.nashville
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import classify, RAW, WEB, census_blocks, census_homes, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "nashville", 32616  # WGS 84 / UTM zone 16N
DIR = RAW / SLUG
CITY_TAX = 1_260.825e6  # FY2027 current-year real property tax to Metro's own funds (983.0314 + 260.3038 + 3.774 + 13.7162)
GSD_RATE = 2.782 * (983.0314 + 260.3038) / 1945.9273  # the non-school part of the GSD rate, per $100
USD_RATE = 0.032  # the USD's extra rate (2.814 less 2.782), all Metro's own
TOTAL = 1_959.0731 + 311.2  # general funds and the debt service funds less the schools'
STREETS = 212.8259  # infrastructure and transportation
EVERY_LOT = 116.532 + 311.2  # recreation, culture and conservation; Metro's own debt service
USD = {"USD", "CBID", "GBID", "MBID", "SNDU"}
OUT_OF_COUNTY = {"Williamson", "Wilson", "Robertson", "Cheatham", "Rutherford", "USA"}
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_47037_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
LABELS = {"houses": "Houses and duplexes", "condos": "Condominiums", "apartments": "Apartment buildings (three units or more)", "commercial": "Commercial",
          "industrial": "Industrial", "exempt": "Exempt and public land", "vacant": "Vacant land", "farm": "Farms", "other": "Common areas and other"}
CLASS = {"houses": "houses", "condos": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial", "exempt": "public",
         "vacant": "vacant", "farm": "other", "other": "other"}
EXEMPT = ("CHURCH", "SCHOOL OR COLLEGE", "METRO", "FEDERAL", "STATE", "PARK OR RECREATION", "CEMETERY", "NON-PROFIT", "RELIGIOUS", "GOVERNMENT")


def group(d: str) -> tuple[str, float]:
    """A land use's group and its Tennessee assessment ratio."""
    d = str(d).upper()
    if any(k in d for k in EXEMPT):
        return "exempt", 0.0
    if d.startswith(("SINGLE FAMILY", "DUPLEX", "ZERO LOT LINE", "MOBILE HOME", "RESIDENTIAL COMBO", "RURAL COMBO")):
        return "houses", 0.25
    if d.startswith("RESIDENTIAL CONDO"):
        return "condos", 0.25
    if d.startswith(("TRIPLEX", "QUADPLEX", "APARTMENT", "DORMITORY")):
        return "apartments", 0.40
    if d.startswith(("VACANT RESIDENTIAL", "VACANT RESIENTIAL", "VACANT RURAL")):
        return "vacant", 0.25
    if d.startswith("VACANT"):
        return "vacant", 0.40
    if d.startswith(("FARM", "AGRICULTURAL")):
        return "farm", 0.25
    if any(k in d for k in ("WAREHOUSE", "WARHOUSE", "MANUFACTURING", "OPEN STORAGE", "INDUSTRIAL", "DISTRIBUTION")):
        return "industrial", 0.40
    return "commercial", 0.40


def lots() -> gpd.GeoDataFrame:
    p = gpd.read_parquet(DIR / "parcels.parquet")
    p = p[~p["FEATURETYPE"].isin(OUT_OF_COUNTY)].to_crs(CRS)
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    p["value"], p["land"] = num("TotlAppr"), num("LandAppr")
    p["built"] = num("ImprAppr") > 0
    gr = p["LUDesc"].map(group)
    p["desc"] = p["LUDesc"].fillna("").astype(str)
    p["group"], p["ratio"] = gr.str[0], gr.str[1].astype(float)
    p.loc[p["FEATURETYPE"].isin(["Common Area", "Open Space"]) & p["group"].ne("exempt"), "group"] = "other"
    usd = p["TaxDist"].astype(str).str.strip().isin(USD)
    p["raw"] = p["value"] * p["ratio"] * np.where(usd, GSD_RATE + USD_RATE, GSD_RATE) / 100
    p["key"] = p.geometry.normalize().to_wkb(hex=True)  # condominium units stacked on their building's outline
    n = p.groupby("key")["STANPAR"].transform("size")
    p.loc[(n > 1) & p["group"].eq("houses"), "group"] = "condos"
    agg = p.groupby("key").agg(desc=("desc", "first"), value=("value", "sum"), land=("land", "max"), raw=("raw", "sum"), built=("built", "any"),
                               group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    out = gpd.GeoDataFrame(agg.reset_index(drop=True), geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    out = out[out.geometry.area > 0].reset_index(drop=True)
    out["tax"] = out["raw"] * CITY_TAX / out["raw"].sum()
    out.loc[(out["tax"] <= 0) & ~out["group"].isin(["exempt", "other"]), "group"] = "exempt"
    return out


def streets() -> gpd.GeoSeries:
    f = DIR / "tl_roads_47037.zip"
    if not f.exists():
        r = requests.get(TIGER, timeout=600, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        f.write_bytes(r.content)
    r = gpd.read_file(f"zip://{f}")
    return r[r["MTFCC"].isin(KEEP)].to_crs(CRS).geometry


def build() -> None:
    p = lots()
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & (p["group"] != "vacant")
    p["homes"] = census_homes(p, census_blocks("47", ("037",), CRS))
    spend = {"streets": STREETS * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TOTAL - STREETS - EVERY_LOT) * 1e6}
    cost, info = spread(p, streets(), spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=False)  # subgroups; transport and utilities to other
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Nashville", "country": "United States", "centre": [36.17, -86.78], "year": 2026, "currency": "USD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": (1_448.2285 + 130.1274) * 1e6,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Nashville: tax ${summary['tax_total'] / 1e6:,.0f}M on {len(p):,} lots; budget spread ${info['total'] / 1e6:,.0f}M "
          f"(streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero; "
          f"homes {p['homes'].sum():,.0f}")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
