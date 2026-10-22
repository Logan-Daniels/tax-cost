"""London: fetch the inputs that come from map services: the 2021 census output areas (ONS, generalised and clipped
to the coast) in London's bounding box, 2,000 a page, five pages at once, in British National Grid.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.london_fetch
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import requests

from ..common import RAW

DIR = RAW / "london"
OA = "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/Output_Areas_2021_EW_BGC_V2/FeatureServer/0/query"
BOX = {"geometry": "-0.52,51.28,0.34,51.70", "geometryType": "esriGeometryEnvelope", "inSR": 4326, "spatialRel": "esriSpatialRelIntersects"}


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    total = requests.get(OA, timeout=120, params={"where": "1=1", **BOX, "returnCountOnly": "true", "f": "json"}).json()["count"]

    def get(off):
        for attempt in range(8):
            try:
                r = requests.get(OA, timeout=240, params={"where": "1=1", **BOX, "outFields": "OA21CD,LSOA21CD,LSOA21NM", "outSR": 27700,
                                                          "f": "geojson", "orderByFields": "FID", "resultOffset": off, "resultRecordCount": 2000})
                r.raise_for_status()
                got = r.json().get("features")
                if got is None:
                    raise ValueError("no features")
                return got
            except Exception:
                time.sleep(4 * (attempt + 1))
        raise SystemExit(f"failed at offset {off}")

    with ThreadPoolExecutor(5) as ex:
        feats = [x for got in ex.map(get, range(0, total, 2000)) for x in got]
    g = gpd.GeoDataFrame.from_features(feats, crs=27700)
    g.to_parquet(DIR / "oa2021.parquet")
    print(f"London box: {len(g):,} of {total:,} output areas")


if __name__ == "__main__":
    main()
