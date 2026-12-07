"""Charlotte's parcels with Mecklenburg County's mass-appraisal values (meckgis TaxParcel_camadata, open data), the City's
tax district only (taxmundist CHARLOTTE: 334,095 parcels), paged 2,000 at a time and saved page by page. Owner names
are not requested: the study needs values, uses, units and areas only.

The layer repeats a parcel once per building (each record with the parcel's whole value) and lists condominium units under
their building's parcel id (each with its own value); charlotte.py sorts the two apart. Building and total values come
back as integers read as doubles (about 1e-318): charlotte.py reads their bits back as integers.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.charlotte_fetch
"""
from __future__ import annotations

import io
import json
import time
import urllib.parse
import urllib.request

import geopandas as gpd
import pandas as pd

from ..common import RAW

D = RAW / "charlotte"
Q = "https://meckgis.mecklenburgcountync.gov/server/rest/services/TaxParcel_camadata/FeatureServer/0/query"
FIELDS = ("objectid_1,pid,commonpid,parcel_type,condo_town_flag,lusecode,landuse_description,totlandval,totalyardval,totalbldgval,totalvalue,"
          "exemption,heatedarea,legalacres,ownertype,taxmundist,taxspecdist,taxfiredist,address,resunits,comunits,bldgtype,yearbuilt,totalarea")
PAGE = 2000
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"


def page(offset: int) -> gpd.GeoDataFrame:
    q = {"where": "taxmundist='CHARLOTTE'", "outFields": FIELDS, "outSR": 32119, "orderByFields": "objectid_1", "resultOffset": offset,
         "resultRecordCount": PAGE, "f": "geojson"}
    for attempt in range(6):
        try:
            req = urllib.request.Request(Q + "?" + urllib.parse.urlencode(q), headers={"User-Agent": UA})  # the server turns away urllib's own
            with urllib.request.urlopen(req, timeout=300) as r:
                # parsed here, not by GDAL: ArcGIS flags a page that has more after it, and GDAL then tries to fetch the rest itself
                return gpd.GeoDataFrame.from_features(json.loads(r.read())["features"], crs=32119)
        except Exception as e:  # noqa: BLE001
            print(f"  offset {offset}: {e}; retrying", flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"offset {offset} failed")


def main() -> None:
    (D / "pages").mkdir(parents=True, exist_ok=True)
    offset = 0
    while True:
        f = D / "pages" / f"p_{offset:07d}.parquet"
        if not f.exists():
            g = page(offset)
            if g.empty:
                break
            g.to_parquet(f)
            if offset % 40_000 == 0:
                print(f"  {offset + len(g):,} parcels", flush=True)
        offset += PAGE
    parts = [gpd.read_parquet(p) for p in sorted((D / "pages").glob("p_*.parquet"))]
    g = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)
    g.to_parquet(D / "parcels.parquet")
    print(f"{len(g):,} parcels saved", flush=True)


if __name__ == "__main__":
    main()
