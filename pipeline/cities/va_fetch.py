"""Greater Washington: fetch the Virginia members' parcels. Arlington's REA Property Polygons; Fairfax County's Parcels,
its 2026 assessed values and its parcels data (land use, living units). Every layer by object ID: the IDs first
(returnIdsOnly), then the records in chunks of 1,000 with several requests at once, which avoids deep offsets.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.va_fetch
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import pandas as pd
import requests

from ..common import RAW

FX = "https://services1.arcgis.com/ioennV6PpG5Xodq0/arcgis/rest/services/{}/FeatureServer/0/query"
LAYERS = {
    "arlington/polygons.parquet": ("https://services1.arcgis.com/JrtUzVcH8S2wnzVH/arcgis/rest/services/REA_Property_Polygons/FeatureServer/0/query", "RPCMSTR", True, "1=1"),
    "fairfax/parcels.parquet": (FX.format("Parcels"), "PIN,PARCEL_TYPE", True, "1=1"),
    "fairfax/assessed_2026.parquet": (FX.format("Tax_Administration_Real_Estate_Assessed_Values"), "PARID,TAXYR,APRLAND,APRBLDG,APRTOT", False, "TAXYR=2026"),
    "fairfax/parcels_data.parquet": (FX.format("Tax_Administration_Real_Estate_Parcels_Data"), "PARID,TAXYR,LIVUNIT,LUC_DESC,ZONING_DESC", False, "1=1"),
}


def fetch(url: str, fields: str, geometry: bool, where: str) -> list[dict]:
    ids = requests.get(url, timeout=300, params={"where": where, "returnIdsOnly": "true", "f": "json"}).json()["objectIds"]
    ids.sort()

    def get(chunk):
        for attempt in range(8):
            try:
                r = requests.post(url, timeout=300, data={"objectIds": ",".join(map(str, chunk)), "outFields": fields, "f": "geojson" if geometry else "json",
                                                          "returnGeometry": "true" if geometry else "false", "outSR": 4326})
                r.raise_for_status()
                d = r.json()
                return d["features"]
            except (requests.RequestException, ValueError, KeyError):
                time.sleep(5 * (attempt + 1))
        raise SystemExit(f"{url} failed")

    with ThreadPoolExecutor(6) as ex:
        return [f for got in ex.map(get, [ids[i:i + 1000] for i in range(0, len(ids), 1000)]) for f in got]


def main() -> None:
    for name, (url, fields, geometry, where) in LAYERS.items():
        dest = RAW / name
        if dest.exists():
            print(f"  {name}: already here", flush=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        feats = fetch(url, fields, geometry, where)
        if geometry:
            gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(dest)
        else:
            pd.DataFrame([f["attributes"] for f in feats]).to_parquet(dest)
        print(f"  {name}: {len(feats):,}", flush=True)


if __name__ == "__main__":
    main()
