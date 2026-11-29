"""Florida parcels from the statewide cadastral layer (FloridaGIO / FDEP: the Department of Revenue's tax roll on every
parcel: just value, non-school taxable value, land-use code, residential units, living area), for one county's taxing
authority, by object ID.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.fl_fetch 39 TA tampa
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.fl_fetch 26 GS jacksonville -82.06,30.10,-81.38,30.59 8   # tiled
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import requests

from ..common import RAW

Q = "https://services9.arcgis.com/Gh9awoU677aKree0/arcgis/rest/services/Florida_Statewide_Cadastral/FeatureServer/0/query"
FIELDS = "PARCEL_ID,CO_NO,TAX_AUTH_C,ASMNT_YR,DOR_UC,PA_UC,JV,AV_NSD,TV_NSD,LND_VAL,NO_RES_UNT,TOT_LVG_AR,NO_BULDNG,ACT_YR_BLT,PUBLIC_LND,PHY_CITY"


def ids_for(where: str, bbox: str | None, tiles: int) -> list[int]:
    """Object IDs, asked for tile by tile over bbox (x0,y0,x1,y1 in degrees) when one request is too big for the server."""
    if not bbox:
        return requests.get(Q, timeout=300, params={"where": where, "returnIdsOnly": "true", "f": "json"}).json()["objectIds"]
    x0, y0, x1, y1 = map(float, bbox.split(","))
    out = set()
    for i in range(tiles):
        for j in range(tiles):
            env = f"{x0 + (x1 - x0) * i / tiles},{y0 + (y1 - y0) * j / tiles},{x0 + (x1 - x0) * (i + 1) / tiles},{y0 + (y1 - y0) * (j + 1) / tiles}"
            for attempt in range(6):
                try:
                    r = requests.get(Q, timeout=90, params={"where": where, "geometry": env, "geometryType": "esriGeometryEnvelope", "inSR": 4326,
                                                             "spatialRel": "esriSpatialRelIntersects", "returnIdsOnly": "true", "f": "json"})
                    got = r.json().get("objectIds") or []
                    out.update(got)
                    print(f"  tile {i * tiles + j + 1}/{tiles * tiles}: {len(got):,} ids ({len(out):,} so far)", flush=True)
                    break
                except Exception:
                    time.sleep(10 * (attempt + 1))
    return list(out)


def main(county: str, auth: str, slug: str, bbox: str | None = None, tiles: str = "6") -> None:
    where = f"CO_NO={county}" if auth == "ALL" else f"CO_NO={county} AND TAX_AUTH_C='{auth}'"  # ALL: the whole county
    ids = sorted(ids_for(where, bbox, int(tiles)))
    print(f"{len(ids):,} object ids", flush=True)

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
    main(*sys.argv[1:6])
