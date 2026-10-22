"""Detroit: fetch the City's current parcel file (taxable values, property class, tax status, improvement flag and
acreage, with outlines), 1,000 a page, five pages at once.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.detroit_fetch
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import requests

from ..common import RAW

DIR = RAW / "detroit"
LAYER = "https://services2.arcgis.com/qvkbeam7Wirps6zC/arcgis/rest/services/parcel_file_current/FeatureServer/0/query"
FIELDS = ("parcel_id,property_class,property_class_description,use_code,use_code_description,zoning_district,num_buildings,tax_status,"
          "tax_status_description,amt_assessed_value,amt_taxable_value,amt_land_value,is_improved,total_acreage,total_floor_area,year_built,"
          "related_parcel_id")


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    total = requests.get(LAYER, timeout=120, params={"where": "1=1", "returnCountOnly": "true", "f": "json"}).json()["count"]

    def get(off):
        for attempt in range(8):
            try:
                r = requests.get(LAYER, timeout=240, params={"where": "1=1", "outFields": FIELDS, "outSR": 4326, "f": "geojson",
                                                              "orderByFields": "object_id", "resultOffset": off, "resultRecordCount": 1000})
                r.raise_for_status()
                got = r.json().get("features")
                if got is None:
                    raise ValueError("no features")
                return got
            except Exception:
                time.sleep(4 * (attempt + 1))
        raise SystemExit(f"failed at offset {off}")

    with ThreadPoolExecutor(5) as ex:
        feats = [x for got in ex.map(get, range(0, total, 1000)) for x in got]
    g = gpd.GeoDataFrame.from_features(feats, crs=4326)
    g.to_parquet(DIR / "parcels.parquet")
    print(f"Detroit: {len(g):,} of {total:,} parcels")


if __name__ == "__main__":
    main()
