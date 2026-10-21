"""Download what the Chicago build needs: the Cook County parcel outlines in the City (GIS layer 44, by 10-digit PIN),
the Assessor's parcel universe for the City (class and point for every PIN), the 2025 assessed values (board of review
final, for the 2025 taxes paid in 2026) for the City's eight townships, and the list of tax-exempt parcels.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.chicago_fetch
"""
from __future__ import annotations

import time

import geopandas as gpd
import requests

from ..common import RAW

DIR = RAW / "chicago"
LAYER = "https://gis.cookcountyil.gov/traditional/rest/services/cookVwrDynmc/MapServer/44/query"
SOCRATA = "https://datacatalog.cookcountyil.gov/resource/{}.csv"
TOWNSHIPS = "('Hyde Park','Jefferson','Lake','Lake View','North Chicago','Rogers Park','South Chicago','West Chicago')"
TABLES = {
    "universe.csv": ("pabr-t5kh", "pin,pin10,class,tax_code,lon,lat", "census_place_geoid='1714000'"),
    "values_2025.csv": ("uzyt-m557", "pin,class,board_land,board_bldg,board_tot,certified_tot", f"year='2025' AND township_name in {TOWNSHIPS}"),
    "exempt_2025.csv": ("vgzx-68gb", "pin,class,owner_name", "year='2025'"),
}


def tables() -> None:
    for name, (dataset, cols, where) in TABLES.items():
        dest = DIR / name
        if dest.exists():
            continue
        r = requests.get(SOCRATA.format(dataset), params={"$select": cols, "$where": where, "$limit": 2_000_000}, timeout=1800)
        r.raise_for_status()
        dest.write_bytes(r.content)
        print(f"  {name}: {r.content.count(b'\n') - 1:,} rows", flush=True)


def outlines() -> None:
    out = DIR / "parcels"
    out.mkdir(parents=True, exist_ok=True)
    off, part, feats, per, chunk = 0, 0, [], 2000, 50_000
    while True:
        dest = out / f"part_{part:03d}.parquet"
        if dest.exists() and not feats:
            off, part = off + chunk, part + 1
            continue
        for attempt in range(6):
            try:
                r = requests.get(LAYER, timeout=180, params={"where": "City='CHICAGO'", "outFields": "Pin10", "outSR": 4326, "f": "geojson",
                                                              "orderByFields": "OBJECTID", "resultOffset": off, "resultRecordCount": per})
                r.raise_for_status()
                got = r.json().get("features", [])
                break
            except Exception:
                time.sleep(5 * (attempt + 1))
        else:
            raise SystemExit(f"failed at offset {off}")
        feats += got
        off += len(got)
        if len(feats) >= chunk or len(got) < per:
            if feats:
                gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(dest)
                print(f"  {dest.name}: {len(feats):,} outlines (offset {off:,})", flush=True)
            feats, part = [], part + 1
        if len(got) < per:
            break


if __name__ == "__main__":
    DIR.mkdir(parents=True, exist_ok=True)
    tables()
    outlines()
