"""Jacksonville: every parcel's share of the consolidated City's FY2026-27 General Services District property tax,
against its General Fund, spread as in DECISIONS.md.

Jacksonville and Duval County are one government (as Nashville and Davidson County are); the General Services District
is all of the county but the three beach cities and Baldwin, which levy their own taxes. Florida taxes each parcel's
non-school taxable value (market value less the Homestead exemptions, homesteads capped by Save Our Homes); the City's
tax is that value times 11.1919 mills (held for FY2026-27), from the Department of Revenue's 2026 roll (FloridaGIO's
statewide layer, taxing authority GS); part passes to the tax increment districts. Costs: the General Fund/GSD,
about $2.03 billion (Sheriff $673.6M, Fire and Rescue $400.1M), with Public Works ($63.5M, FY2025-26) along the streets,
Parks, Recreation and Community Services ($57.2M) over all lots, and the rest over taxed lots with buildings; only the
shares matter, since costs are scaled to the tax. As for Tampa, condominium units are folded into their complexes and
large parcels are clipped back from the water; homes are the roll's residential units.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.fl_fetch 26 GS jacksonville   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.jacksonville
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely
import shapely.errors

from ..common import classify, fl_dor_text, RAW, WEB, census_blocks, census_homes, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "jacksonville", 32617  # WGS 84 / UTM zone 17N
DIR = RAW / SLUG
MILLAGE = 11.1919 / 1000
SHARES = {"streets": 63.5, "every_lot": 57.2, "taxed_lot": 2026.0 - 63.5 - 57.2}  # General Fund/GSD, $M
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_12031_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
LABELS = {"houses": "Houses and mobile homes", "condos": "Condominiums and co-operatives", "apartments": "Apartment buildings", "commercial": "Commercial",
          "industrial": "Industrial", "exempt": "Exempt, institutional and public land", "vacant": "Vacant land", "farm": "Agricultural", "other": "Other"}
CLASS = {"houses": "houses", "condos": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial", "exempt": "public",
         "vacant": "vacant", "farm": "other", "other": "other"}


def group(code) -> str:
    c = pd.to_numeric(str(code)[:3], errors="coerce")
    if np.isnan(c):
        return "other"
    c = int(c)
    if c in (0, 10, 40):
        return "vacant"
    if c in (1, 2, 6, 7):
        return "houses"
    if c in (4, 5):
        return "condos"
    if c in (3, 8):
        return "apartments"
    if 11 <= c <= 39:
        return "commercial"
    if 41 <= c <= 49:
        return "industrial"
    if 50 <= c <= 69:
        return "farm"
    if 70 <= c <= 89:
        return "exempt"
    return "other"


def water() -> gpd.GeoSeries:
    """Duval County's water areas (TIGER 2025 AREAWATER), to take the bay bottoms out of the lots."""
    f = DIR / "tl_areawater_12031.zip"
    if not f.exists():
        r = requests.get("https://www2.census.gov/geo/tiger/TIGER2025/AREAWATER/tl_2025_12031_areawater.zip", timeout=600, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        f.write_bytes(r.content)
    return gpd.read_file(f"zip://{f}").to_crs(CRS).geometry


def lots() -> gpd.GeoDataFrame:
    """The roll's parcels. Florida's condominium units carry zero-area outlines inside their complex's common-element
    parcel, so each unit is folded into the parcel that contains it; large parcels are clipped back from the water (the
    roll includes submerged bay bottoms as public land)."""
    p = gpd.read_parquet(DIR / "parcels.parquet").to_crs(CRS)
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    p["value"], p["land"], p["tv"] = num("JV"), num("LND_VAL"), num("TV_NSD")
    p["built"] = p["value"] > p["land"]
    p["group"] = p["DOR_UC"].map(group)
    p["desc"] = p["DOR_UC"].map(fl_dor_text)  # Florida's use code in words
    p["homes"] = num("NO_RES_UNT").where(p["group"].isin(["houses", "condos", "apartments"]), 0.0)
    unit = p.geometry.area < 20  # condominium units and other point-like records
    base = p[~unit].copy()
    base["key"] = base.geometry.normalize().to_wkb(hex=True)
    agg = base.groupby("key").agg(desc=("desc", "first"), value=("value", "sum"), land=("land", "max"), tv=("tv", "sum"), built=("built", "any"), homes=("homes", "sum"),
                                  group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    out = gpd.GeoDataFrame(agg.reset_index(drop=True), geometry=base.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS)
    u = p[unit]
    pts = gpd.GeoDataFrame(u[["value", "tv", "homes", "group"]].reset_index(drop=True), geometry=u.geometry.representative_point().values, crs=CRS)
    j = gpd.sjoin_nearest(pts, out[["geometry"]], how="inner", max_distance=150)  # units sit on their complex's edges
    j = j[~j.index.duplicated()]
    add = j.groupby("index_right").agg(value=("value", "sum"), tv=("tv", "sum"), homes=("homes", "sum"), condo=("group", lambda g: (g == "condos").any()))
    out.loc[add.index, "value"] += add["value"]
    out.loc[add.index, "tv"] += add["tv"]
    out.loc[add.index, "homes"] += add["homes"]
    out.loc[add.index[add["condo"].values], "group"] = "condos"
    out.loc[add.index, "built"] = True
    print(f"  {len(u):,} unit records folded into {len(add):,} parcels ({len(j) / max(len(u), 1) * 100:.1f}% placed)")
    big = out.geometry.area > 50e4
    if big.any():
        w = water().make_valid()
        w = shapely.make_valid(w[w.intersects(out.loc[big].geometry.union_all())].union_all())

        def clip_water(g):
            g = shapely.make_valid(g)
            try:
                return g.difference(w)
            except shapely.errors.GEOSException:  # a bad ring: snap to a 10 cm grid and try again
                try:
                    return shapely.difference(g, w, grid_size=0.1)
                except shapely.errors.GEOSException:
                    return g

        out.loc[big, "geometry"] = out.loc[big].geometry.map(clip_water)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    out = out[out.geometry.area > 0].reset_index(drop=True)
    out["tax"] = out["tv"] * MILLAGE
    out.loc[(out["tax"] <= 0) & ~out["group"].isin(["other", "vacant"]), "group"] = "exempt"
    return out


def streets() -> gpd.GeoSeries:
    f = DIR / "tl_roads_12031.zip"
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
    total = p["tax"].sum()
    spend = {k: total * v / sum(SHARES.values()) for k, v in SHARES.items()}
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
    meta = {"slug": SLUG, "name": "Jacksonville", "country": "United States", "centre": [30.33, -81.66], "year": 2026, "currency": "USD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Jacksonville: tax ${summary['tax_total'] / 1e6:,.0f}M on {len(p):,} lots; budget spread ${info['total'] / 1e6:,.0f}M "
          f"(streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero; "
          f"homes {p['homes'].sum():,.0f}")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
