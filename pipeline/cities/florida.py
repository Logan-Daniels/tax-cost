"""Shared steps for Florida's statewide roll (FloridaGIO's cadastral layer, the Department of Revenue's parcels): land-use
groups from the DOR codes; condominium units, which the roll draws as half-metre boxes on their complex's edge, folded
into the nearest outlined parcel; and large parcels clipped back from the water, since the roll includes submerged bay
bottoms as public land. tampa.py and jacksonville.py carry the same steps inline.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely
import shapely.errors

from ..common import RAW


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


def water(county_fips: str, crs) -> gpd.GeoSeries:
    f = RAW / "florida" / f"tl_areawater_{county_fips}.zip"
    if not f.exists():
        r = requests.get(f"https://www2.census.gov/geo/tiger/TIGER2025/AREAWATER/tl_2025_{county_fips}_areawater.zip", timeout=600, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        f.write_bytes(r.content)
    return gpd.read_file(f"zip://{f}").to_crs(crs).geometry


def lots(path: Path, crs, county_fips: str) -> gpd.GeoDataFrame:
    """Lots with value, land, taxable value (tv), built, homes and group; tax is left to the caller (each municipality's
    rate or revenue)."""
    p = gpd.read_parquet(path).to_crs(crs)
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0)  # noqa: E731
    p["value"], p["land"], p["tv"] = num("JV"), num("LND_VAL"), num("TV_NSD")
    p["built"] = p["value"] > p["land"]
    p["group"] = p["DOR_UC"].map(group)
    p["homes"] = num("NO_RES_UNT").where(p["group"].isin(["houses", "condos", "apartments"]), 0.0)
    unit = p.geometry.area < 20
    base = p[~unit].copy()
    base["key"] = base.geometry.normalize().to_wkb(hex=True)
    agg = base.groupby("key").agg(value=("value", "sum"), land=("land", "max"), tv=("tv", "sum"), built=("built", "any"), homes=("homes", "sum"),
                                  group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    out = gpd.GeoDataFrame(agg.reset_index(drop=True), geometry=base.drop_duplicates("key").set_index("key").geometry.reindex(agg.index).values, crs=crs)
    u = p[unit]
    if len(u):
        pts = gpd.GeoDataFrame(u[["value", "tv", "homes", "group"]].reset_index(drop=True), geometry=u.geometry.representative_point().values, crs=crs)
        j = gpd.sjoin_nearest(pts, out[["geometry"]], how="inner", max_distance=150)
        j = j[~j.index.duplicated()]
        add = j.groupby("index_right").agg(value=("value", "sum"), tv=("tv", "sum"), homes=("homes", "sum"), condo=("group", lambda g: (g == "condos").any()))
        for c in ("value", "tv", "homes"):
            out.loc[add.index, c] += add[c]
        out.loc[add.index[add["condo"].values], "group"] = "condos"
        out.loc[add.index, "built"] = True
        print(f"  {len(u):,} unit records folded into {len(add):,} parcels ({len(j) / len(u) * 100:.1f}% placed)", flush=True)
    big = out.geometry.area > 50e4
    if big.any():
        w = water(county_fips, crs).make_valid()
        w = shapely.make_valid(w[w.intersects(out.loc[big].geometry.union_all())].union_all())

        def clip_water(g):
            g = shapely.make_valid(g)
            try:
                return g.difference(w)
            except shapely.errors.GEOSException:
                try:
                    return shapely.difference(g, w, grid_size=0.1)
                except shapely.errors.GEOSException:
                    return g

        out.loc[big, "geometry"] = out.loc[big].geometry.map(clip_water)
    out["geometry"] = out.geometry.make_valid().buffer(0)
    return out[out.geometry.area > 0].reset_index(drop=True)
