"""South Bend's parcels (gis.southbendin.gov LandRecords/Parcels MapServer/0): values, exemptions, class, district, net tax."""
import time, requests, geopandas as gpd
from concurrent.futures import ThreadPoolExecutor
U = "https://gis.southbendin.gov/arcgis/rest/services/LandRecords/Parcels/MapServer/0/query"
F = "PARCELID,TAXTYPE,TAXUNIT,PARCELSTAT,PAYYEAR,REALLANDVA,REALIMPROV,TAXDIST,CLASSCODE,PROPTYPE,ACREAGE,TNETTAX,TAXPAYYR,TIFAREAUID,EXEMPT1,EXEMPTAMT1,EXEMPT2,EXEMPTAMT2,EXEMPT3,EXEMPTAMt3,Total_Fini,PROP_ADDR"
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
    feats = [f for got in ex.map(get, [ids[i:i + 500] for i in range(0, len(ids), 500)]) for f in got]
gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet("/Users/logandaniels/Documents/GitHub/tax-cost/data/raw/south-bend/parcels.parquet"); print("parcels", len(feats))
