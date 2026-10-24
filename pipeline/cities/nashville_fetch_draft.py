import time, requests, geopandas as gpd
from concurrent.futures import ThreadPoolExecutor
U = "https://services2.arcgis.com/HdTo6HJqh92wn4D8/arcgis/rest/services/Parcels_view/FeatureServer/0/query"
F = "STANPAR,FEATURETYPE,FLOORNUMBER,ParID,TaxDist,LUCode,LUDesc,LandAppr,ImprAppr,TotlAppr,Acres,Zoning"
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
gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet("data/raw/nashville/parcels.parquet"); print("parcels", len(feats))
