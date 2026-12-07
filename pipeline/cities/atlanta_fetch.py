"""Atlanta: the City's parcels with the county assessors' values (gis.atlantaga.gov OpenDataService1 layer 25, TaxParcel:
171,175 parcels in Fulton and DeKalb, tax year 2025) and Fulton County's exemption codes (its open Tax_Parcels layer)
for the City's tax districts (05, 05T, 05V, 05W, 05Z), which say which houses are homesteaded. Owner fields are not
requested. Pages of 2,000, saved one by one.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.atlanta_fetch
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request

import geopandas as gpd
import pandas as pd

from ..common import RAW

D = RAW / "atlanta"
CITY = "https://gis.atlantaga.gov/dpcd/rest/services/OpenDataService1/FeatureServer/25/query"
FULTON = "https://gismaps.fultoncountyga.gov/arcgispub/rest/services/OpenData/Tax_Parcels/MapServer/0/query"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"}


def get(url: str, q: dict) -> dict:
    for attempt in range(8):
        try:
            req = urllib.request.Request(url + "?" + urllib.parse.urlencode(q), headers=UA)
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            print(f"  {q.get('resultOffset')}: {e}; retrying", flush=True)
            time.sleep(15 * (attempt + 1))
    raise RuntimeError("failed")


def pages(url: str, out: str, q: dict, geometry: bool) -> None:
    (D / out).mkdir(parents=True, exist_ok=True)
    offset = 0
    while True:
        f = D / out / f"p_{offset:07d}.parquet"
        if not f.exists():
            d = get(url, {**q, "resultOffset": offset, "resultRecordCount": 2000, "f": "geojson" if geometry else "json"})
            feats = d.get("features", [])
            if not feats:
                break
            if geometry:
                gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(f)
            else:
                pd.DataFrame([x["attributes"] for x in feats]).to_parquet(f)
            if offset % 40_000 == 0:
                print(f"  {out}: {offset + len(feats):,}", flush=True)
        offset += 2000


def main() -> None:
    pages(CITY, "city_pages", {"where": "1=1", "outFields": "PARCELID,LOWPARCELID,CLASSCD,CLASSDSCRP,LIVUNITS,TOT_APPR,LANDAPPR,IMPR_APPR,CNTASSDVAL,TAXYEAR,SITECITY",
                                "orderByFields": "OBJECTID", "outSR": 4326}, geometry=True)
    pages(FULTON, "fulton_pages", {"where": "TaxDist LIKE '05%'", "outFields": "ParcelID,TaxDist,ExCode,ClassCode,LUCode,LivUnits",
                                   "orderByFields": "OBJECTID", "returnGeometry": "false"}, geometry=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
