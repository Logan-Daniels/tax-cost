"""Tucson: the City of Tucson's parcels from Pima County's public parcel service (PAREGION_LANDUSE: paregion with land
use), with the limited net assessed (taxable) value, full cash value, use, property type, zoning and year built. Owner,
mailing and editor fields are not requested.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.tucson_fetch
"""
from __future__ import annotations

import time

import geopandas as gpd
import requests

from ..common import RAW

D = RAW / "tucson"
URL = "https://services3.arcgis.com/9coHY2fvuFjG9HQX/arcgis/rest/services/PAREGION_LANDUSE/FeatureServer/0/query"
FIELDS = "OBJECTID,PARCEL,PARCEL_USE,LANDMEAS,LANDUNIT,JURIS_OL,TAXAREA,TAXYR,LIMNET,FCV,GISAREA,USE_DESC,SPT_DESC,PPT_DESC,CURZONE_OL,YearBuilt"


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
                    r = requests.get(URL, timeout=180, params={"where": f"OBJECTID>{last}", "outFields": FIELDS, "orderByFields": "OBJECTID",
                                                               "outSR": 4326, "f": "geojson", "resultRecordCount": 2000})
                    r.raise_for_status()
                    js = r.json()
                    if "error" in js:
                        raise ValueError(js["error"])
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
