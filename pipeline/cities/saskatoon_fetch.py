"""Saskatoon's property assessment layers (the City's Property Assessment service): parcels with assessed values, and the
units (condominiums and strata) table, by object ID, into data/raw/saskatoon/.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.saskatoon_fetch
"""
import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import pandas as pd
import requests

from ..common import RAW

S = "https://services2.arcgis.com/eJz9754Ox6TaFSC2/arcgis/rest/services/PropertyAssessmentPRD/FeatureServer"


def fetch(layer: int, geometry: bool) -> list:
    url = f"{S}/{layer}/query"
    ids = sorted(requests.get(url, timeout=300, params={"where": "1=1", "returnIdsOnly": "true", "f": "json"}).json()["objectIds"])

    def get(chunk):
        for a in range(8):
            try:
                r = requests.post(url, timeout=300, data={"objectIds": ",".join(map(str, chunk)), "outFields": "*", "f": "geojson" if geometry else "json",
                                                          "returnGeometry": "true" if geometry else "false", "outSR": 4326})
                r.raise_for_status()
                return r.json()["features"]
            except Exception:
                time.sleep(5 * (a + 1))
        raise SystemExit("failed")

    with ThreadPoolExecutor(6) as ex:
        return [f for got in ex.map(get, [ids[i:i + 1000] for i in range(0, len(ids), 1000)]) for f in got]


def main() -> None:
    d = RAW / "saskatoon"
    p = fetch(9, True)
    gpd.GeoDataFrame.from_features(p, crs=4326).to_parquet(d / "parcels.parquet")
    u = fetch(100, False)
    pd.DataFrame([f["attributes"] for f in u]).to_parquet(d / "units.parquet")
    print("parcels", len(p), "units", len(u))


if __name__ == "__main__":
    main()
