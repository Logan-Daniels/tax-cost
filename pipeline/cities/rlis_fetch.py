"""Portland-area tax lots from Metro's RLIS (Taxlots (Public), layer 3): land, building and real market value, Measure 50
assessed value, land use, floor area, ownership and city, for one city, by object ID.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.rlis_fetch PORTLAND portland
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import requests

from ..common import RAW

Q = "https://services2.arcgis.com/McQ0OlIABe29rJJy/arcgis/rest/services/Taxlots_(Public)/FeatureServer/3/query"


def main(city: str, slug: str) -> None:
    ids = sorted(requests.get(Q, timeout=300, params={"where": f"JURIS_CITY='{city}'", "returnIdsOnly": "true", "f": "json"}).json()["objectIds"])

    def get(chunk):
        for a in range(8):
            try:
                r = requests.post(Q, timeout=300, data={"objectIds": ",".join(map(str, chunk)), "outFields": "*", "f": "geojson", "outSR": 4326})
                r.raise_for_status()
                return r.json()["features"]
            except Exception:
                time.sleep(5 * (a + 1))
        raise SystemExit("failed")

    with ThreadPoolExecutor(6) as ex:
        feats = [f for got in ex.map(get, [ids[i:i + 1000] for i in range(0, len(ids), 1000)]) for f in got]
    (RAW / slug).mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(RAW / slug / "parcels.parquet")
    print(city, "tax lots", len(feats))


if __name__ == "__main__":
    main(*sys.argv[1:3])
