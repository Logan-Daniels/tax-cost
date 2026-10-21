"""Download the City of Los Angeles's parcels with their 2026 roll values from LA County's parcel map service, 1,000 a
request, into Parquet chunks of 50,000 (it resumes where it stopped).

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.la_fetch
"""
from __future__ import annotations

import time

import geopandas as gpd
import requests

from ..common import RAW

URL = "https://public.gis.lacounty.gov/public/rest/services/LACounty_Cache/LACounty_Parcel/MapServer/0/query"
FIELDS = ("AIN,UseType,UseCode,UseDescription,Units1,YearBuilt1,SQFTmain1,Roll_Year,Roll_LandValue,Roll_ImpValue,Roll_PersPropValue,"
          "Roll_FixtureValue,Roll_HomeOwnersExemp,Roll_RealEstateExemp,Roll_PersPropExemp,Roll_FixtureExemp")
DIR = RAW / "la" / "parcels"
PER, CHUNK = 1000, 50_000


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    off, part, feats = 0, 0, []
    while True:
        dest = DIR / f"part_{part:03d}.parquet"
        if dest.exists() and not feats:
            off += CHUNK
            part += 1
            continue
        for attempt in range(6):
            try:
                r = requests.get(URL, timeout=180, params={"where": "TaxRateCity='LOS ANGELES'", "outFields": FIELDS, "outSR": 4326,
                                                            "f": "geojson", "orderByFields": "OBJECTID", "resultOffset": off,
                                                            "resultRecordCount": PER})
                r.raise_for_status()
                got = r.json().get("features", [])
                break
            except Exception:
                time.sleep(5 * (attempt + 1))
        else:
            raise SystemExit(f"failed at offset {off}")
        feats += got
        off += len(got)
        if len(feats) >= CHUNK or len(got) < PER:
            if feats:
                gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(dest)
                print(f"  {dest.name}: {len(feats):,} parcels (offset {off:,})", flush=True)
            feats, part = [], part + 1
        if len(got) < PER:
            break


if __name__ == "__main__":
    main()
