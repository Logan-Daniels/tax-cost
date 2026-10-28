"""Wake County's parcels (maps.wake.gov Property/Parcels MapServer/0) with values, use, units and exemption status."""
import time, requests, geopandas as gpd
from concurrent.futures import ThreadPoolExecutor
U = "https://maps.wake.gov/arcgis/rest/services/Property/Parcels/MapServer/0/query"
F = "PIN_NUM,REID,BLDG_VAL,LAND_VAL,TOTAL_VALUE_ASSD,BILLCLASS,BILLING_CLASS_DECODE,PROPDESC,HEATEDAREA,CITY,CITY_DECODE,TYPE_AND_USE,TYPE_USE_DECODE,UNITS,TOTUNITS,LAND_CLASS,LAND_CLASS_DECODE,EXEMPTDESC,EXEMPTSTAT,YEAR_BUILT"
ids = requests.get(U, timeout=300, params={"where": "1=1", "returnIdsOnly": "true", "f": "json"}).json()["objectIds"]; ids.sort()
def get(chunk):
    for a in range(8):
        try:
            r = requests.post(U, timeout=300, data={"objectIds": ",".join(map(str, chunk)), "outFields": F, "f": "geojson", "outSR": 4326}); r.raise_for_status()
            return r.json()["features"]
        except Exception:
            time.sleep(5 * (a + 1))
    raise SystemExit("failed")
with ThreadPoolExecutor(6) as ex:
    feats = [f for got in ex.map(get, [ids[i:i + 1000] for i in range(0, len(ids), 1000)]) for f in got]
gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet("/Users/logandaniels/Documents/GitHub/tax-cost/data/raw/raleigh/wake_parcels.parquet"); print("parcels", len(feats))
