"""Utah's standardised county parcels (UGRC's Land Information Records, e.g. Parcels_SaltLake_LIR): market and land value,
property class, primary residence, exemption, units and floor area, for one city, by object ID.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.utah_fetch SaltLake "Salt Lake City" salt-lake-city
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import requests

from ..common import RAW


def main(county: str, city: str, slug: str) -> None:
    q = f"https://services1.arcgis.com/99lidPhWCzftIe9K/arcgis/rest/services/Parcels_{county}_LIR/FeatureServer/0/query"
    ids = sorted(requests.get(q, timeout=300, params={"where": f"PARCEL_CITY='{city}'", "returnIdsOnly": "true", "f": "json"}).json()["objectIds"])

    def get(chunk):
        for a in range(8):
            try:
                r = requests.post(q, timeout=300, data={"objectIds": ",".join(map(str, chunk)), "outFields": "*", "f": "geojson", "outSR": 4326})
                r.raise_for_status()
                return r.json()["features"]
            except Exception:
                time.sleep(5 * (a + 1))
        raise SystemExit("failed")

    with ThreadPoolExecutor(6) as ex:
        feats = [f for got in ex.map(get, [ids[i:i + 1000] for i in range(0, len(ids), 1000)]) for f in got]
    (RAW / slug).mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(RAW / slug / "parcels.parquet")
    print(city, "parcels", len(feats))


if __name__ == "__main__":
    main(*sys.argv[1:4])
