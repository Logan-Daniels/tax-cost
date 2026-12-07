"""Charlotte: every parcel's City property tax for FY2027 against the City's FY2027 General Fund and its tax-funded debt
service, spread as in DECISIONS.md.

North Carolina taxes all property at one rate: Charlotte's is 29.30 cents per $100 of assessed value for FY2027 (up
from 27.41), so each parcel's tax is its taxable value times 0.00293. Taxable value follows the county's exemption on
each parcel: public, religious, educational, charitable and similar owners pay nothing; elderly and disabled
homeowners exclude the greater of $25,000 or half the value; disabled veterans the first $45,000; historic properties
are taxed on half; builders' inventory on its land only; brownfields on their land and half their buildings (the
midpoint of the five-year declining exclusion). The Municipal Service Districts' extra rates are left out.

Costs: the FY2027 adopted General Fund ($1,044.5 million, p. 71 of the budget book) and the 3.06 cents of the rate
levied for municipal debt service ($71.8 million, p. 63). Transportation and Solid Waste Services along the streets
(Charlotte's waste collection sits in the General Fund); debt service over all lots; the rest (police, fire, general
services, housing, planning and the offices) over taxed lots with buildings. Pay-as-you-go capital is left out, and
the County runs Charlotte's parks. Water, storm water, aviation and transit are enterprises outside the General Fund.

Lots: Mecklenburg County's parcels with mass-appraisal values (charlotte_fetch.py), in the City's tax district. The
layer repeats a parcel once per building, each copy with the parcel's whole value (counted once, homes summed over the
buildings), and lists condominium units under their building's parcel (values summed). Where the county leaves the unit
count blank, a built house or townhouse is one home, and an apartment parcel takes its building value over the building
value per home of the apartment parcels of its decade that give a count (at least two).

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.charlotte
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "charlotte", 32119  # NAD83 / North Carolina (metres)
DIR = RAW / SLUG
RATE = 0.2930 / 100  # FY2027 adopted, per dollar of assessed value
TOTAL = 1044.477975 + 71.832528  # General Fund; the levy for municipal debt service
STREETS = 46.227090 + 96.703853  # Transportation; Solid Waste Services
EVERY_LOT = 71.832528  # municipal debt service
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_37119_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
FULL = {"CITY", "COUNTY", "STATE", "FEDERAL", "RELIGIOUS", "EDUCATIONAL - GOVERNMENTAL", "EDUCATIONAL NOT OWNED/OPERATED BY GOV OR RELIG",
        "EDUCATIONAL OPERATED ONLY BE RELIG ORGANIZATION", "CHARITABLE", "CHARITABLE - HOSPITAL", "VACANT CHARITABLE", "SCIENTIFIC - LITERARY",
        "HOUSING - LOW/MOD INCOME", "HOUSING - SICK, AGED, INFIRM", "LODGES", "CONTINUING CARE RETIREMENT CENTER", "HOMEOWNERS ASSOCIATION",
        "RECYCLING/POLLUTION"}
# ordered: the first rule whose words appear in the county's description decides the group
RULES = [("COMMON", "other"), ("CONDOMINIUM HIGH RISE", "condos"), ("OFFICE CONDOMINIUM", "commercial"), ("COMMERCIAL CONDOMINIUM", "commercial"),
         ("MEDICAL CONDOMINIUM", "commercial"), ("WAREHOUSE CONDOMINIUM", "industrial"), ("CONDOMINIUM", "condos"), ("TOWN HOUSE", "townhouses"),
         ("TOWNHOUSE AFFORDABLE", "townhouses"), ("MULTI FAMIL", "apartments"), ("MOBILE HOME PARK", "apartments"), ("HOUSING AUTHORITY", "apartments"),
         ("HOME FOR THE AGED", "apartments"), ("SINGLE FAMILY", "houses"), ("HOMESITE", "houses"), ("MOBILE HOME", "houses"), ("PATIO HOME", "houses"),
         ("RESIDENTIAL AFFORDABLE", "houses"), ("R101", "houses"),
         ("SCHOOL", "exempt"), ("COLLEGE", "exempt"), ("CHURCH", "exempt"), ("HOSPITALS - PUBLIC", "exempt"), ("COUNTY PROPERTY", "exempt"),
         ("OTHER MUNICIPAL", "exempt"), ("MUNICIPAL", "exempt"), ("AIRPORT", "exempt"), ("STATE PROP", "exempt"), ("FEDERAL", "exempt"),
         ("FIRE DEPARTMENT", "exempt"), ("JAIL", "exempt"), ("WATER PLANT", "exempt"), ("GREENWAY", "exempt"), ("REC AREA", "exempt"),
         ("INSTITUTIONAL", "exempt"),
         ("INDUSTRIAL", "industrial"), ("MANUFACTURING", "industrial"), ("WAREHOUSING", "industrial"), ("TRUCK TERMINAL", "industrial"),
         ("MINING", "industrial"), ("PETROLEUM", "industrial"), ("RECYCLING", "industrial"), ("BREWERY", "industrial"), ("PACKING", "industrial"),
         ("LUMBER", "industrial"), ("DISPOSAL", "industrial"), ("LABORATORY", "industrial"),
         ("FOREST", "farm"), ("AGRICULTURAL", "farm"), ("WOODLAND", "farm"), ("HORTICULTURAL", "farm"),
         ("RIGHT OF WAY", "other"), ("ROADWAY", "other"), ("UTILITY", "other"), ("RAIL", "other"), ("WASTELAND", "other"), ("FLOOD", "other"),
         ("FLUM/SWIM", "other"), ("RETENTION", "other"), ("WETLAND", "other"), ("SUBMERGED", "other"), ("ISLAND", "other"), ("BUFFER", "other"),
         ("WELL LOT", "other"), ("EASEMENT", "other"), ("HAZARD", "other"), ("NO LAND INTEREST", "other"), ("UNSUITABLE", "other"),
         ("COS NO AV", "other")]
LABELS = {"houses": "Houses", "townhouses": "Townhouses", "condos": "Condominiums", "apartments": "Apartment buildings", "commercial": "Commercial",
          "industrial": "Industrial", "exempt": "Exempt and public land", "vacant": "Vacant land", "farm": "Farms and forest",
          "other": "Common areas and other"}
CLASS = {"houses": "houses", "townhouses": "multi", "condos": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial",
         "exempt": "public", "vacant": "vacant", "farm": "other", "other": "other"}


def group_of(desc: str) -> str:
    d = str(desc).upper()
    for word, g in RULES:
        if word in d:
            return g
    return "commercial"  # the rest are businesses: offices, shops, hotels, restaurants, garages, golf courses and the like


def bits(s: pd.Series) -> pd.Series:
    """The layer serves building and total values as integers read as doubles (about 1e-318): take their bits back."""
    x = pd.to_numeric(s, errors="coerce").fillna(0).to_numpy("float64").copy()
    small = (np.abs(x) < 1e-300) & (x != 0)
    x[small] = x[small].view(np.int64)
    return pd.Series(x, index=s.index)


def taxable(ex: pd.Series, value: pd.Series, land: pd.Series, bldg: pd.Series) -> pd.Series:
    e = ex.fillna("").astype(str).str.strip().str.upper()
    t = value.copy()
    t[e.isin(FULL)] = 0.0
    home = e.isin(["ELDERLY/HOMESTEAD EXCLUSION", "DISABLED/HOMSSTEAD EXCLUSION"])
    t[home] = (value - np.maximum(25_000, 0.5 * value)).clip(lower=0)[home]
    vet = e.eq("VETERANS - SPECIAL HOUSING")
    t[vet] = (value - 45_000).clip(lower=0)[vet]
    hist = e.eq("HISTORICAL DEFERMENT")
    t[hist] = 0.5 * value[hist]
    builders = e.str.startswith("BUILDERS INVENTORY")
    t[builders] = land[builders]
    brown = e.eq("BROWNFIELD")
    t[brown] = (land + 0.5 * bldg)[brown]
    return t


def lots() -> gpd.GeoDataFrame:
    p = gpd.read_parquet(DIR / "parcels.parquet").to_crs(CRS)
    p["value"], p["bldg"] = bits(p["totalvalue"]), bits(p["totalbldgval"])
    p["land"] = pd.to_numeric(p["totlandval"], errors="coerce").fillna(0)
    p["units"] = pd.to_numeric(p["resunits"], errors="coerce").fillna(0)
    p["year"] = pd.to_numeric(p["yearbuilt"], errors="coerce").fillna(0)
    p = p.drop_duplicates([c for c in p.columns if c not in ("objectid_1", "geometry")]).copy()  # true repeats
    p["key"] = p["pid"].astype(str)
    many = p.groupby("key")["value"].transform("nunique") > 1  # condominium units under their building's parcel
    p["group"] = p["landuse_description"].map(group_of)
    p["desc"] = p["landuse_description"].fillna("").astype(str)
    p["taxable"] = taxable(p["exemption"], p["value"], p["land"], p["bldg"])
    one = p[~many].groupby("key").agg(value=("value", "first"), land=("land", "first"), bldg=("bldg", "first"), taxable=("taxable", "first"),
                                      homes=("units", "sum"), year=("year", "max"), group=("group", "first"), desc=("desc", "first"))
    unit = p[many].groupby("key").agg(value=("value", "sum"), land=("land", "max"), bldg=("bldg", "sum"), taxable=("taxable", "sum"),
                                      homes=("units", "sum"), year=("year", "max"), group=("group", lambda g: g.mode().iat[0]), desc=("desc", "first"))
    agg = pd.concat([one, unit])
    geom = p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index)
    out = gpd.GeoDataFrame(agg.reset_index(), geometry=geom.values, crs=CRS)
    built_uses = out["group"].isin(["houses", "townhouses", "condos", "apartments", "commercial", "industrial"])
    out.loc[built_uses & (out["bldg"] <= 0), "group"] = "vacant"
    out["homes"] = out["homes"].where(out["group"].isin(["houses", "townhouses", "condos", "apartments"]), 0.0)
    out["built"] = out["bldg"] > 0
    # the county leaves the unit count blank on some homes: a built house or townhouse is one home; an apartment parcel
    # takes its building value over the building value per home of the apartment parcels of its decade that give a count,
    # at least two (heated area repeats on every building's record, so it can't be summed safely)
    one_home = out["group"].isin(["houses", "townhouses"]) & out["built"] & (out["homes"] <= 0)
    out.loc[one_home, "homes"] = 1.0
    flats = out["group"].eq("apartments") & (out["homes"] <= 0)
    decade = (out["year"].clip(lower=1960, upper=2020) // 10 * 10).astype(int)
    known = out["group"].eq("apartments") & (out["homes"] > 0) & (out["bldg"] > 0)
    per_home = out[known].groupby(decade[known])["bldg"].sum() / out[known].groupby(decade[known])["homes"].sum()
    rate = decade.map(per_home).fillna(float(out.loc[known, "bldg"].sum() / out.loc[known, "homes"].sum()))
    out.loc[flats, "homes"] = np.maximum(2.0, (out.loc[flats, "bldg"] / rate[flats]).round())
    out.attrs["apartment_value_per_home"] = {int(k): round(float(v)) for k, v in per_home.items()}
    out.attrs["homes_estimated"] = int(one_home.sum() + flats.sum())
    out["geometry"] = out.geometry.make_valid().buffer(0)
    out = out[out.geometry.area > 0].reset_index(drop=True)
    out["tax"] = out["taxable"] * RATE
    out.loc[(out["tax"] <= 0) & ~out["group"].isin(["other"]), "group"] = "exempt"
    return out


def streets() -> gpd.GeoSeries:
    f = DIR / "tl_roads_37119.zip"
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
    meta = {"slug": SLUG, "name": "Charlotte", "country": "United States", "centre": [35.23, -80.84], "year": 2026, "currency": "USD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Charlotte: tax ${summary['tax_total'] / 1e6:,.0f}M on {len(p):,} lots (taxable ${p['taxable'].sum() / 1e9:,.1f}bn of ${p['value'].sum() / 1e9:,.1f}bn); "
          f"budget spread ${info['total'] / 1e6:,.0f}M (streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; "
          f"{len(g):,} squares, {summary['cells_surplus']:,} above zero; homes {p['homes'].sum():,.0f}")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
