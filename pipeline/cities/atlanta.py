"""Atlanta: every parcel's City property tax for tax year 2026 (FY2027) against the City's FY2027 General Fund, its parks
levy and its bond levy, spread as in DECISIONS.md.

Georgia taxes 40% of value (the county's assessed value, CNTASSDVAL, on the City's parcel layer) less exemptions, at
the City's 2026 millage: 9.52 operating and 1.00 parks on the operating digest, 0.85 for bonds on the bond digest (the
City's 2026 Final Five Year History). Homestead exemptions aren't on the parcels, but the totals are in the digest:
$8,969.9M off the operating digest and $1,704.2M off the bond digest (the floating homestead freezes values for
operations only). Fulton County's exemption codes say which parcels are homesteaded; the exemptions are shared over
them in proportion to assessed value, separately for each digest, taking all exemptions as homestead (the digest
doesn't split them). The City's DeKalb parcels have no codes here: each house takes the expected share, Fulton's
homesteaded fraction of residential value times the reduction. Exempt classes (E1-E6) pay nothing.

Costs: the FY2027 adopted General Fund by department ($994.6M; ATLbudget, from the City's budget documents) and what
the parks levy ($52.8M) and the bond levy ($51.0M) raise. Transportation and Public Works along the streets; Parks and
Recreation, the parks levy and the bond levy over every lot; the rest over taxed lots with buildings. Water and solid
waste are enterprises outside the General Fund.

Lots: the City's parcel layer (atlanta_fetch.py); condominium units, stacked on their building's outline (repeated,
and digitised a little differently each time), are summed when their centres are within 2 m and areas within 1%.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.atlanta
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "atlanta", 26916  # NAD83 / UTM zone 16N
DIR = RAW / SLUG
MILLS_OP, MILLS_BOND = (9.52 + 1.00) / 1000, 0.85 / 1000
EXEMPT_OP, EXEMPT_BOND = 8_969_907_715, 1_704_197_560
GF = {"Police": 324.4, "Fire Rescue": 146.2, "Non-Departmental": 137.3, "Transportation": 56.4, "Parks & Recreation": 54.7, "Information Management": 34.6,
      "Executive Offices": 27.8, "Corrections": 27.7, "City Planning": 25.3, "Public Works": 23.9, "Finance": 20.5, "Enterprise Asset Management": 20.2,
      "Municipal Court": 16.8, "City Council": 15.8, "Law": 13.5, "Solicitor": 12.1, "Human Resources": 9.9, "Public Defender": 6.1, "Procurement": 5.4,
      "Customer Service (ATL311)": 4.7, "Grants & Community Development": 2.9, "Citizen Review Board": 2.2, "Auditor": 2.1, "Ethics": 1.7,
      "Inspector General": 1.4, "Labor & Employment Services": 1.1}  # $M; the rest of the $994.6M is in offices under $1M
GF_TOTAL, PARKS_LEVY, BOND_LEVY = 994.643093, 52.761517, 51.023143
STREETS = GF["Transportation"] + GF["Public Works"]
EVERY_LOT = GF["Parks & Recreation"] + PARKS_LEVY + BOND_LEVY
TOTAL = GF_TOTAL + PARKS_LEVY + BOND_LEVY
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_{}_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
LABELS = {"houses": "Houses", "condos": "Condominiums and townhouses on shared outlines", "apartments": "Apartment buildings", "commercial": "Commercial",
          "industrial": "Industrial", "exempt": "Exempt and public land", "vacant": "Vacant land", "other": "Utilities and other"}
CLASS = {"houses": "houses", "condos": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial", "exempt": "public",
         "vacant": "vacant", "other": "other"}


def parcels() -> gpd.GeoDataFrame:
    c = gpd.GeoDataFrame(pd.concat([gpd.read_parquet(f) for f in sorted((DIR / "city_pages").glob("*.parquet"))], ignore_index=True), crs=4326).to_crs(CRS)
    f = pd.concat([pd.read_parquet(x) for x in sorted((DIR / "fulton_pages").glob("*.parquet"))], ignore_index=True)
    norm = lambda s: s.astype(str).str.replace(" ", "", regex=False).str.upper()  # noqa: E731
    c["k"], f["k"] = norm(c["PARCELID"]), norm(f["ParcelID"])
    c = c.merge(f.drop_duplicates("k")[["k", "ExCode"]], on="k", how="left", indicator=True)
    num = lambda col: pd.to_numeric(c[col], errors="coerce").fillna(0.0)  # noqa: E731
    c["assessed"], c["value"], c["land"], c["impr"] = num("CNTASSDVAL"), num("TOT_APPR"), num("LANDAPPR"), num("IMPR_APPR")
    c["units"] = num("LIVUNITS")
    cls = c["CLASSCD"].fillna("").astype(str).str.strip().str.upper()
    c["cls"] = cls
    c["fulton"] = c["_merge"].eq("both")
    c["home"] = c["ExCode"].fillna("").astype(str).str.upper().str.startswith("H")
    resid = cls.str.startswith("R")
    # Fulton's homesteaded share of residential assessed value stands in for the City's DeKalb houses
    fr = c["fulton"] & resid
    h = float(c.loc[fr & c["home"], "assessed"].sum() / c.loc[fr, "assessed"].sum())
    expected = np.where(c["fulton"], c["home"].astype(float), np.where(resid, h, 0.0))
    base = float((c["assessed"] * expected).sum())
    r_op, r_bond = min(EXEMPT_OP / base, 1.0), min(EXEMPT_BOND / base, 1.0)
    c["taxable_op"] = c["assessed"] * (1 - expected * r_op)
    c["taxable_bond"] = c["assessed"] * (1 - expected * r_bond)
    c["tax"] = c["taxable_op"] * MILLS_OP + c["taxable_bond"] * MILLS_BOND
    c.attrs.update({"homestead_share_of_residential": h, "reduction_op": r_op, "reduction_bond": r_bond, "homestead_base": base})
    return c


def group_of(c: pd.DataFrame) -> pd.Series:
    cls = c["cls"]
    g = np.select([cls.str.startswith("E"), cls.str.startswith("U"), cls.str.startswith("I"),
                   cls.str.startswith("C") & (c["units"] >= 5), cls.str.startswith("C"), cls.str.startswith("R") & (c["units"] >= 5),
                   cls.str.startswith("R")],
                  ["exempt", "other", "industrial", "apartments", "commercial", "apartments", "houses"], "other")
    g = pd.Series(g, index=c.index)
    g[(c["impr"] <= 0) & g.isin(["houses", "apartments", "commercial", "industrial"])] = "vacant"
    return g


def lots() -> gpd.GeoDataFrame:
    c = parcels()
    c["group"] = group_of(c)
    c["desc"] = np.where(c["cls"].str.startswith("U"), "utility", "")  # the class is all the roll says; OpenStreetMap finds the rest
    # condominium units stacked on their building's outline: the layer repeats the outline for each unit, digitised a little
    # differently each time (one complex: 91 copies within 5 m2), so units share a lot when their centres are within 2 m
    # and their areas within 1%
    ctr = c.geometry.centroid
    c["key"] = ((ctr.x / 2).round().astype("int64").astype(str) + "_" + (ctr.y / 2).round().astype("int64").astype(str) + "_"
                + (np.log(c.geometry.area.clip(lower=1)) * 100).round().astype("int64").astype(str))
    n = c.groupby("key")["k"].transform("size")
    c.loc[(n > 1) & c["group"].eq("houses"), "group"] = "condos"
    c["homes"] = c["units"].where(c["group"].isin(["houses", "condos", "apartments"]), 0.0)
    c.loc[c["group"].isin(["houses", "condos"]) & (c["homes"] <= 0), "homes"] = 1.0
    agg = c.groupby("key").agg(desc=("desc", "first"), tax=("tax", "sum"), value=("value", "sum"), land=("land", "max"), impr=("impr", "sum"), homes=("homes", "sum"),
                               group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    out = gpd.GeoDataFrame(agg.reset_index(drop=True), geometry=c.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    out = out[out.geometry.area > 0].reset_index(drop=True)
    out.loc[(out["tax"] <= 0) & ~out["group"].isin(["other"]), "group"] = "exempt"
    out.attrs.update(c.attrs)
    return out


def streets() -> gpd.GeoSeries:
    parts = []
    for county in ("13121", "13089"):  # Fulton, DeKalb
        f = DIR / f"tl_roads_{county}.zip"
        if not f.exists():
            r = requests.get(TIGER.format(county), timeout=600, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            f.write_bytes(r.content)
        r = gpd.read_file(f"zip://{f}")
        parts.append(r[r["MTFCC"].isin(KEEP)].to_crs(CRS).geometry)
    return pd.concat(parts, ignore_index=True)


def build() -> None:
    p = lots()
    p["taxed"] = p["tax"] > 0
    p["built"] = p["impr"] > 0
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
    meta = {"slug": SLUG, "name": "Atlanta", "country": "United States", "centre": [33.76, -84.42], "year": 2026, "currency": "USD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups,
               "homestead": {k2: float(v) for k2, v in p.attrs.items()}}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    a = p.attrs
    print(f"Atlanta: tax ${summary['tax_total'] / 1e6:,.0f}M on {len(p):,} lots (homestead reduction {a['reduction_op']:.1%} operating, {a['reduction_bond']:.1%} bonds; "
          f"Fulton's homesteaded share of residential value {a['homestead_share_of_residential']:.1%}); budget spread ${info['total'] / 1e6:,.0f}M "
          f"(streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero; "
          f"homes {p['homes'].sum():,.0f}")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
