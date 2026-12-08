"""Download MapPLUTO from NYC Planning's ArcGIS feature service, 2,000 lots a request, into Parquet chunks of 50,000.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.nyc_fetch
"""
from __future__ import annotations

import time

import geopandas as gpd
import requests

from ..common import RAW

URL = "https://services5.arcgis.com/GfwWNkhOj9bNBqoJ/arcgis/rest/services/MAPPLUTO/FeatureServer/0/query"
FIELDS = "BBL,Borough,BldgClass,LandUse,ZoneDist1,LotArea,BldgArea,ResArea,OfficeArea,RetailArea,GarageArea,StrgeArea,FactryArea,OtherArea,UnitsRes,UnitsTotal,AssessLand,AssessTot,ExemptTot,YearBuilt,CondoNo,OwnerType"
DIR = RAW / "nyc" / "pluto"


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    off, part, feats = 0, 0, []
    while True:
        dest = DIR / f"part_{part:03d}.parquet"
        if dest.exists() and not feats:  # done in an earlier run
            off += 50_000
            part += 1
            continue
        for attempt in range(5):
            try:
                r = requests.get(URL, timeout=180, params={"where": "1=1", "outFields": FIELDS, "outSR": 4326, "f": "geojson",
                                                            "orderByFields": "OBJECTID", "resultOffset": off, "resultRecordCount": 2000})
                r.raise_for_status()
                got = r.json().get("features", [])
                break
            except Exception:
                time.sleep(5 * (attempt + 1))
        else:
            raise SystemExit(f"failed at offset {off}")
        feats += got
        off += len(got)
        if len(feats) >= 50_000 or len(got) < 2000:
            if feats:
                gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(dest)
                print(f"  {dest.name}: {len(feats):,} lots (offset {off:,})", flush=True)
            feats, part = [], part + 1
        if len(got) < 2000:
            break


if __name__ == "__main__":
    main()
