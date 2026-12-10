"""Christchurch: every rating unit in Christchurch City from the Council's open data (OpenData/Property FeatureServer
layer 13, RevaluationRatingUnit: current capital, land and improvement values, land use and the differential rating
category, with the unit's outline). Street addresses are not requested.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.christchurch_fetch
"""
from __future__ import annotations

import time

import geopandas as gpd
import requests

from ..common import RAW

D = RAW / "christchurch"
URL = "https://gis.ccc.govt.nz/server/rest/services/OpenData/Property/FeatureServer/13/query"
FIELDS = ("drvRevaluationRatingUnitID,RatingUnitID,ParcelID,ValuationRollNumber,CurrentRevisionDate,CurrentCapitalValue,CurrentLandValue,"
          "CurrentImprovementValue,LandUseDescription,PropertyDifferentialCategory")
OID = "drvRevaluationRatingUnitID"


def main() -> None:
    out = D / "units"
    out.mkdir(parents=True, exist_ok=True)
    last, part = 0, 0
    while True:
        dest = out / f"part_{part:03d}.parquet"
        if dest.exists():
            last = int(gpd.read_parquet(dest)[OID].max())
            part += 1
            continue
        feats = []
        while len(feats) < 40_000:
            for attempt in range(8):
                try:
                    r = requests.get(URL, timeout=180, params={"where": f"{OID}>{last}", "outFields": FIELDS, "orderByFields": OID,
                                                               "outSR": 4326, "geometryPrecision": 6, "f": "geojson", "resultRecordCount": 500})  # outlines are heavy: small pages
                    r.raise_for_status()
                    js = r.json()
                    if "error" in js:
                        raise ValueError(js["error"])
                    break
                except (requests.RequestException, ValueError):
                    time.sleep(10 * (attempt + 1))
            else:
                raise RuntimeError(f"rating unit service failed after {last}")
            page = js.get("features", [])
            if not page:
                break
            feats += page
            last = max(f["properties"][OID] for f in page)
        if not feats:
            break
        gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(dest)
        print(f"  {dest.name}: {len(feats):,} rating units (to {last:,})", flush=True)
        part += 1
        if len(feats) < 40_000:
            break


if __name__ == "__main__":
    main()
