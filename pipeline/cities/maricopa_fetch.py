"""Greater Phoenix: every Maricopa County Assessor parcel (Parcel_Data_View, as phoenix_fetch; owner fields not
requested), for the region's cities and towns; the builder assigns each parcel to the place whose limits hold it.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.maricopa_fetch
"""
from __future__ import annotations

import time

import geopandas as gpd
import requests

from ..common import RAW
from .phoenix_fetch import FIELDS, URL

D = RAW / "maricopa"


def main() -> None:
    out = D / "parcels"
    out.mkdir(parents=True, exist_ok=True)
    last, part = 0, 0
    while True:
        dest = out / f"part_{part:03d}.parquet"
        if dest.exists():
            last = int(gpd.read_parquet(dest)["OBJECTID"].max())
            part += 1
            continue
        feats = []
        while len(feats) < 40_000:
            for attempt in range(8):
                try:
                    r = requests.get(URL, timeout=180, params={"where": f"OBJECTID>{last}", "outFields": FIELDS,
                                                               "orderByFields": "OBJECTID", "outSR": 4326, "f": "geojson", "resultRecordCount": 2000})
                    r.raise_for_status()
                    js = r.json()
                    break
                except (requests.RequestException, ValueError):
                    time.sleep(10 * (attempt + 1))
            else:
                raise RuntimeError(f"parcel service failed after OBJECTID {last}")
            page = js.get("features", [])
            if not page:
                break
            feats += page
            last = max(f["properties"]["OBJECTID"] for f in page)
        if not feats:
            break
        gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(dest)
        print(f"  {dest.name}: {len(feats):,} parcels (to OBJECTID {last:,})", flush=True)
        part += 1
        if len(feats) < 40_000:
            break




if __name__ == "__main__":
    main()
