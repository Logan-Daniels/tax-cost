"""Greater Philadelphia (Pennsylvania suburbs with open rolls): Montgomery County's tax parcels (the county's Assessor
Map, TAXPIN) and assessment data (its open data hub: PARCEL_NUMBER, CLASS, LAND_USE, LIV_UNITS, TOTAL_ASSESSMENT,
MUNI_CODE), and Chester County's parcels with their assessments (UPI, MUNI, LUC, CLASS, TOT_ASSESS). Every layer by
object ID in chunks, several requests at once, into data/raw/montgomery_pa/ and data/raw/chester/.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.pa_fetch
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import pandas as pd
import requests

from ..common import RAW

LAYERS = {
    "montgomery_pa/parcels.parquet": ("https://gis.montcopa.org/arcgis/rest/services/IAS/Assessor_Map/MapServer/0/query", "TAXPIN,PARCELTYPE", True),
    "montgomery_pa/assessment.parquet": ("https://services1.arcgis.com/kOChldNuKsox8qZD/arcgis/rest/services/Montgomery_County_Assessment_Data/FeatureServer/0/query",
                                         "PARCEL_NUMBER,CLASS,LAND_USE,LIV_UNITS,TOTAL_ASSESSMENT,TOTAL_APPRAISAL,MUNI_CODE,UNIT", False),
    "chester/parcels.parquet": ("https://services.arcgis.com/G4S1dGvn7PIgYd6Y/arcgis/rest/services/Parcels_owners/FeatureServer/0/query",
                                "UPI,PIN_ASMNT,MUNI,LUC,CLASS,LOT_ASSESS,PROP_ASSESS,TOT_ASSESS,TAXYR", True),
}
UA = {"User-Agent": "Mozilla/5.0 (tax-cost research, logan-daniels.com)"}


def fetch(url: str, fields: str, geometry: bool) -> list[dict]:
    ids = requests.get(url, timeout=300, headers=UA, params={"where": "1=1", "returnIdsOnly": "true", "f": "json"}).json()["objectIds"]
    ids.sort()

    def get(chunk):
        for attempt in range(8):
            try:
                r = requests.post(url, timeout=300, headers=UA, data={"objectIds": ",".join(map(str, chunk)), "outFields": fields,
                                                                      "f": "geojson" if geometry else "json", "returnGeometry": "true" if geometry else "false",
                                                                      "outSR": 4326})
                r.raise_for_status()
                return r.json()["features"]
            except (requests.RequestException, ValueError, KeyError):
                time.sleep(5 * (attempt + 1))
        raise SystemExit(f"{url} failed")

    with ThreadPoolExecutor(6) as ex:
        return [f for got in ex.map(get, [ids[i:i + 1000] for i in range(0, len(ids), 1000)]) for f in got]


def main() -> None:
    for name, (url, fields, geometry) in LAYERS.items():
        dest = RAW / name
        if dest.exists():
            print(f"  {name}: already here", flush=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        feats = fetch(url, fields, geometry)
        if geometry:
            gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(dest)
        else:
            pd.DataFrame([f["attributes"] for f in feats]).to_parquet(dest)
        print(f"  {name}: {len(feats):,}", flush=True)


if __name__ == "__main__":
    main()
