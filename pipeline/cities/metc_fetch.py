"""Twin Cities parcels from the Metropolitan Council's regional parcel layer (arcgis.metc.state.mn.us parcels/Parcels
FeatureServer, one layer per county: values, tax capacity, total tax, use class, exemption, city), by object ID.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.metc_fetch Minneapolis 3 minneapolis
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import requests

from ..common import RAW

URL = "https://arcgis.metc.state.mn.us/data1/rest/services/parcels/Parcels/FeatureServer/{}/query"
FIELDS = ("COUNTY_PIN,CTU_NAME,EMV_LAND,EMV_BLDG,EMV_TOTAL,TAX_CAPAC,TOTAL_TAX,SPEC_ASSES,USECLASS1,USECLASS2,MULTI_USES,TAX_EXEMPT,"
          "DWELL_TYPE,HOME_STYLE,FIN_SQ_FT,YEAR_BUILT,NUM_UNITS,HOMESTEAD,ACRES_POLY,OWNERSHIP")


def fetch(city: str, layer: int) -> list:
    q = URL.format(layer)
    where = "1=1" if city == "ALL" else f"CTU_NAME='{city}'"  # ALL: the whole county layer
    ids = sorted(requests.get(q, timeout=300, params={"where": where, "returnIdsOnly": "true", "f": "json"}).json()["objectIds"])

    def get(chunk):
        for a in range(8):
            try:
                r = requests.post(q, timeout=int(os.environ.get("METC_TIMEOUT", 300)), data={"objectIds": ",".join(map(str, chunk)), "outFields": FIELDS, "f": "geojson", "outSR": 4326,
                                                                                    **({"maxAllowableOffset": os.environ["METC_OFFSET"], "geometryPrecision": 6} if os.environ.get("METC_OFFSET") else {})})
                r.raise_for_status()
                return r.json()["features"]
            except Exception:
                time.sleep(5 * (a + 1))
        raise SystemExit("failed")

    with ThreadPoolExecutor(6) as ex:
        n = int(os.environ.get("METC_CHUNK", 1000))  # smaller chunks for a layer whose big requests time out (Dakota)
        return [f for got in ex.map(get, [ids[i:i + n] for i in range(0, len(ids), n)]) for f in got]


if __name__ == "__main__":
    city, layer, slug = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    feats = fetch(city, layer)
    (RAW / slug).mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(RAW / slug / "parcels.parquet")
    print(city, "parcels", len(feats))
