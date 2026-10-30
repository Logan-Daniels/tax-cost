"""Florida parcels from the statewide cadastral layer (FloridaGIO / FDEP: the Department of Revenue's tax roll on every
parcel: just value, non-school taxable value, land-use code, residential units, living area), for one county's taxing
authority, by object ID.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.fl_fetch 39 TA tampa
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import requests

from ..common import RAW

Q = "https://services9.arcgis.com/Gh9awoU677aKree0/arcgis/rest/services/Florida_Statewide_Cadastral/FeatureServer/0/query"
FIELDS = "PARCEL_ID,CO_NO,TAX_AUTH_C,ASMNT_YR,DOR_UC,PA_UC,JV,AV_NSD,TV_NSD,LND_VAL,NO_RES_UNT,TOT_LVG_AR,NO_BULDNG,ACT_YR_BLT,PUBLIC_LND,PHY_CITY"


def main(county: str, auth: str, slug: str) -> None:
    ids = sorted(requests.get(Q, timeout=300, params={"where": f"CO_NO={county} AND TAX_AUTH_C='{auth}'", "returnIdsOnly": "true", "f": "json"}).json()["objectIds"])

    def get(chunk):
        for a in range(8):
            try:
                r = requests.post(Q, timeout=300, data={"objectIds": ",".join(map(str, chunk)), "outFields": FIELDS, "f": "geojson", "outSR": 4326})
                r.raise_for_status()
                return r.json()["features"]
            except Exception:
                time.sleep(5 * (a + 1))
        raise SystemExit("failed")

    with ThreadPoolExecutor(6) as ex:
        feats = [f for got in ex.map(get, [ids[i:i + 1000] for i in range(0, len(ids), 1000)]) for f in got]
    (RAW / slug).mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(RAW / slug / "parcels.parquet")
    print(auth, "parcels", len(feats))


if __name__ == "__main__":
    main(*sys.argv[1:4])
