"""San Diego: the City of San Diego's parcels (SITUS_JURIS 'SD') from the County's public parcel service (DPW LEAMS
reference map, layer 16: SanGIS parcels), with their assessed values, tax status, owner-occupied flag (the homeowners'
exemption), tax rate area, land use, units and floor areas. Owner names and addresses are not requested.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.san_diego_fetch
"""
from __future__ import annotations

import time

import geopandas as gpd
import pandas as pd
import requests

from ..common import RAW

D = RAW / "san-diego"
URL = "https://gis-public.sandiegocounty.gov/arcgis/rest/services/DPW/LEAMS_Reference/MapServer/16/query"
FIELDS = ("OBJECTID,APN,PARCELID,SITUS_JURIS,ASR_LAND,ASR_IMPR,ASR_TOTAL,TAXSTAT,OWNEROCC,TRANUM,NUCLEUS_USE_CD,ASR_LANDUSE,UNITQTY,"
          "TOTAL_LVG_AREA,USABLE_SQ_FEET,MULTI,SUB_TYPE,ACREAGE,YEAR_EFFECTIVE")


def main() -> None:
    out = D / "parcels"
    out.mkdir(parents=True, exist_ok=True)
    last, part = 0, 0
    while True:
        dest = out / f"part_{part:03d}.parquet"
        if dest.exists():  # done in an earlier run
            last = int(gpd.read_parquet(dest)["OBJECTID"].max())
            part += 1
            continue
        feats = []
        while len(feats) < 20_000:
            for attempt in range(8):
                try:
                    r = requests.get(URL, timeout=180, headers={"User-Agent": "Mozilla/5.0"},
                                     params={"where": f"SITUS_JURIS='SD' AND OBJECTID>{last}", "outFields": FIELDS, "orderByFields": "OBJECTID",
                                             "outSR": 4326, "f": "geojson", "resultRecordCount": 1000})
                    r.raise_for_status()
                    js = r.json()
                    break
                except (requests.RequestException, ValueError):
                    time.sleep(10 * (attempt + 1))
            else:
                raise RuntimeError(f"parcel service failed after OBJECTID {last}")
            page = js.get("features", [])
            if not page:
                break
            feats += page
            last = max(f["properties"]["OBJECTID"] for f in page)
        if not feats:
            break
        g = gpd.GeoDataFrame.from_features(feats, crs=4326)  # from_features: GDAL would follow the service's paging itself
        g.to_parquet(dest)
        print(f"  {dest.name}: {len(g):,} parcels (to OBJECTID {last:,})", flush=True)
        part += 1
        if len(feats) < 20_000:
            break


if __name__ == "__main__":
    main()
