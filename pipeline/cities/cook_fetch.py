"""Greater Chicago: fetch suburban Cook County's parcels, the same three Assessor tables and the County's parcel
outlines as chicago_fetch.py, for every PIN outside the City of Chicago that a municipality taxes (the universe's
tax_municipality_name), and the Comptroller's annual financial report databases (data2024.zip, data2025.zip, read
with mdbtools) are downloaded by hand into data/raw/cook/.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.cook_fetch
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import requests

from ..common import RAW

DIR = RAW / "cook"
SOCRATA = "https://datacatalog.cookcountyil.gov/resource/{}.csv"
LAYER = "https://gis.cookcountyil.gov/traditional/rest/services/cookVwrDynmc/MapServer/44/query"
SUBURBAN = "tax_municipality_name IS NOT NULL AND tax_municipality_name <> 'CITY OF CHICAGO' AND year='2026'"  # the universe holds only the current year
TABLES = {
    "universe.csv": ("pabr-t5kh", "pin,pin10,class,tax_code,tax_municipality_name,township_name,lon,lat", SUBURBAN),
    "values_2025.csv": ("uzyt-m557", "pin,class,board_land,board_bldg,board_tot,certified_tot,township_name", "year='2025'"),
}


def tables() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    for name, (dataset, cols, where) in TABLES.items():
        dest = DIR / name
        if dest.exists():
            continue
        for attempt in range(4):
            try:
                r = requests.get(SOCRATA.format(dataset), params={"$select": cols, "$where": where, "$limit": 3_000_000}, timeout=3600)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(30)
        dest.write_bytes(r.content)
        print(f"  {name}: {r.content.count(b'\n') - 1:,} rows", flush=True)


def outlines(workers: int = 5) -> None:
    out = DIR / "parcels"
    out.mkdir(parents=True, exist_ok=True)
    where = "City IS NULL OR City <> 'CHICAGO'"
    total = requests.get(LAYER, timeout=120, params={"where": where, "returnCountOnly": "true", "f": "json"}).json()["count"]
    offsets = list(range(0, total, 2000))
    print(f"  outlines: {total:,} in {len(offsets)} pages", flush=True)

    def get(off):
        for attempt in range(8):
            try:
                r = requests.get(LAYER, timeout=240, params={"where": where, "outFields": "Pin10", "outSR": 4326, "f": "geojson",
                                                              "orderByFields": "OBJECTID", "resultOffset": off, "resultRecordCount": 2000})
                r.raise_for_status()
                got = r.json().get("features")
                if got is None:
                    raise ValueError("no features")
                return got
            except Exception:
                time.sleep(4 * (attempt + 1))
        raise SystemExit(f"failed at offset {off}")

    batch = 25  # pages per Parquet file, 50,000 outlines
    for b in range(0, len(offsets), batch):
        dest = out / f"part_{b // batch:03d}.parquet"
        if dest.exists():
            continue
        with ThreadPoolExecutor(workers) as ex:
            feats = [f for got in ex.map(get, offsets[b:b + batch]) for f in got]
        gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(dest)
        print(f"  {dest.name}: {len(feats):,}", flush=True)


if __name__ == "__main__":
    tables()
    outlines()
