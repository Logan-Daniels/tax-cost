"""Greater Los Angeles: fetch the County's parcels (with their roll values) for each of the county's other 87 cities,
by TaxRateCity (the city whose share of the 1% levy a parcel pays), one city at a time and several at once, into
data/raw/la/region/<CITY>.parquet. The City of Los Angeles's own parcels are la_fetch.py's.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.la_region_fetch
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import requests

from ..common import RAW
from .la_fetch import FIELDS, URL

DIR = RAW / "la" / "region"
PER = 1000


def fetch_city(city: str) -> int:
    dest = DIR / f"{city.replace(' ', '_')}.parquet"
    if dest.exists():
        return -1
    feats, off = [], 0
    while True:
        for attempt in range(8):
            try:
                r = requests.get(URL, timeout=240, params={"where": f"TaxRateCity='{city}'", "outFields": FIELDS, "outSR": 4326, "f": "geojson",
                                                            "orderByFields": "OBJECTID", "resultOffset": off, "resultRecordCount": PER})
                r.raise_for_status()
                got = r.json().get("features")
                if got is None:
                    raise ValueError("no features")
                break
            except (requests.RequestException, ValueError):
                time.sleep(5 * (attempt + 1))
        else:
            raise SystemExit(f"{city} failed at offset {off}")
        feats += got
        if len(got) < PER:
            break
        off += len(got)
    DIR.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(dest)
    return len(feats)


def main() -> None:
    cities = [c for c in json.loads((RAW / "la" / "la_cities.json").read_text())["tax_rate_city"] if c and c not in ("LOS ANGELES", "unincorporated")]
    with ThreadPoolExecutor(6) as ex:
        for c, n in zip(cities, ex.map(fetch_city, cities)):
            print(f"  {c}: {'already here' if n < 0 else f'{n:,} parcels'}", flush=True)


if __name__ == "__main__":
    main()
