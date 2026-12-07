"""Portland: every tax lot's share of the City's FY2026-27 property taxes, against what they pay for, spread as in
DECISIONS.md.

Oregon taxes assessed value, which Measure 50 lets rise at most 3% a year, so it is often far below market value (about
40% across Portland's lots). The City's taxes: the permanent rate ($4.5770 per $1,000), the children's levy ($0.4026),
the parks levy (taken as $0.80) and the Fire and Police Disability and Retirement levy ($250.9 million expected),
each lot's share by assessed value; Measure 5's compression isn't modelled. Costs (approximate): the General Fund at
its current service level by bureau for FY2026-27 (City Budget Office: police $318.5M, fire $202.6M, parks about $81M,
public safety directorate $24.0M, emergency management $5.2M; Portland Solutions $65.6M; the rest of the $1,089.7M General
Fund), the parks levy, the children's levy and the FPDR fund: parks over all lots; the rest over taxed lots with
buildings; nothing along the streets, since the Transportation Fund runs on state highway funds, fees and parking (as
Detroit's street fund does). Lots from Metro's RLIS; public-owned lots are exempt; homes from the 2020 census blocks.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.rlis_fetch PORTLAND portland   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.portland
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import classify, RAW, WEB, census_blocks, census_homes, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "portland", 32610  # WGS 84 / UTM zone 10N
DIR = RAW / SLUG
RATE = (4.5770 + 0.4026 + 0.80) / 1000  # permanent, children's, parks, per dollar of assessed value
FPDR = 250.9e6
PARKS = 81e6 + 0.80 / 1000 * 76.0e9  # General Fund and the parks levy
TAXED = 318.5e6 + 202.6e6 + 24.0e6 + 5.2e6 + 65.6e6 + (1089.7e6 - 318.5e6 - 202.6e6 - 81e6 - 24.0e6 - 5.2e6 - 65.6e6) + FPDR + 0.4026 / 1000 * 76.0e9
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_41051_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
LABELS = {"houses": "Houses", "condos": "Condominiums and townhouses on shared outlines", "apartments": "Multi-family", "commercial": "Commercial",
          "industrial": "Industrial", "exempt": "Public and exempt land", "vacant": "Vacant land", "farm": "Rural, farm and forest", "other": "Other"}
CLASS = {"houses": "houses", "condos": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial", "exempt": "public",
         "vacant": "vacant", "farm": "other", "other": "other"}
USES = {"SFR": "houses", "MFR": "apartments", "COM": "commercial", "IND": "industrial", "VAC": "vacant", "RUR": "farm", "AGR": "farm", "FOR": "farm", "PUB": "exempt"}


def lots() -> gpd.GeoDataFrame:
    p = gpd.read_parquet(DIR / "parcels.parquet").to_crs(CRS)
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    p["value"], p["land"], p["av"] = num("TOTALVAL"), num("LANDVAL"), num("ASSESSVAL")
    p["built"] = num("BLDGVAL") > 0
    p["group"] = p["LANDUSE"].astype(str).str.strip().map(USES).fillna("other")
    p["desc"] = p["LANDUSE"].fillna("").astype(str)
    public = pd.to_numeric(p["PUBLIC_OWN"], errors="coerce").fillna(0) > 0
    p.loc[public, "group"] = "exempt"
    p.loc[public, "av"] = 0.0
    p["key"] = p.geometry.normalize().to_wkb(hex=True)  # condominium units stacked on their building's outline
    n = p.groupby("key")["TLID"].transform("size")
    p.loc[(n > 1) & p["group"].isin(["houses", "apartments"]), "group"] = "condos"
    agg = p.groupby("key").agg(desc=("desc", "first"), value=("value", "sum"), land=("land", "max"), av=("av", "sum"), built=("built", "any"),
                               group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    out = gpd.GeoDataFrame(agg.reset_index(drop=True), geometry=p.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=CRS)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    out = out[out.geometry.area > 0].reset_index(drop=True)
    out["tax"] = out["av"] * RATE + out["av"] * FPDR / out["av"].sum()
    out.loc[(out["tax"] <= 0) & ~out["group"].isin(["other", "vacant"]), "group"] = "exempt"
    return out


def streets() -> gpd.GeoSeries:
    f = DIR / "tl_roads_41051.zip"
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
    p["homes"] = census_homes(p, census_blocks("41", ("051", "067", "005"), CRS))
    spend = {"streets": 0.0, "every_lot": PARKS, "taxed_lot": TAXED}
    rd = streets()
    x0, y0, x1, y1 = p.total_bounds
    rd = gpd.clip(gpd.GeoSeries(rd, crs=CRS).cx[x0 - 100:x1 + 100, y0 - 100:y1 + 100], p.geometry.buffer(60).union_all().simplify(20))
    cost, info = spread(p, rd, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=False)  # subgroups; transport and utilities to other
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Portland", "country": "United States", "centre": [45.52, -122.65], "year": 2026, "currency": "USD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Portland: tax ${summary['tax_total'] / 1e6:,.0f}M on {len(p):,} lots; budget spread ${info['total'] / 1e6:,.0f}M "
          f"(streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero; "
          f"homes {p['homes'].sum():,.0f}")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
