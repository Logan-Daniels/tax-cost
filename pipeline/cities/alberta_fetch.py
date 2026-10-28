"""Greater Edmonton's suburbs with open rolls: St. Albert's PropertyInfo parcels (assessment class, assessed value, current
tax levy) and Leduc's address points (assessment property type, assessed value) with its property lines, by object ID.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.alberta_fetch
"""
import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import requests

from ..common import RAW

LAYERS = {"st-albert/parcels.parquet": "https://services1.arcgis.com/fyyY0cNXvmUWvX1x/arcgis/rest/services/LandscapePropertyInfo2026/FeatureServer/0",
          "leduc/points.parquet": "https://services2.arcgis.com/vtWYB5FnXRIsEqCM/arcgis/rest/services/AddressPropertyDetails/FeatureServer/0",
          "leduc/property_lines.parquet": "https://services2.arcgis.com/vtWYB5FnXRIsEqCM/arcgis/rest/services/AddressPropertyDetails/FeatureServer/3"}


def fetch(url: str) -> list:
    q = f"{url}/query"
    ids = sorted(requests.get(q, timeout=300, params={"where": "1=1", "returnIdsOnly": "true", "f": "json"}).json()["objectIds"])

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
        return [f for got in ex.map(get, [ids[i:i + 1000] for i in range(0, len(ids), 1000)]) for f in got]


def main() -> None:
    for name, url in LAYERS.items():
        dest = RAW / name
        if dest.exists():
            continue
        feats = fetch(url)
        gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(dest)
        print(f"  {name}: {len(feats):,}", flush=True)


if __name__ == "__main__":
    main()
