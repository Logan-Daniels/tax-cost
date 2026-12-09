"""Phoenix: the Maricopa County Assessor's parcels with a Phoenix property address (Parcel_Data_View, ASR_Parcels), with
their values, assessment ratio, legal classes, use, exemption and building fields. Owner names and addresses are not
requested.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.phoenix_fetch
"""
from __future__ import annotations

import time

import geopandas as gpd
import requests

from ..common import RAW

D = RAW / "phoenix"
URL = "https://services.arcgis.com/ykpntM6e3tHvzKRJ/arcgis/rest/services/Parcel_Data_View/FeatureServer/0/query"
FIELDS = ("OBJECTID,APN,PropertyCity,FullCashValue,LimitedPropertyValue,AssessmentRatio_Pct,AssessedLimitedPropertyValue,LandFullCashValue,"
          "ImprovementFullCashValue,ExemptStatus,ExemptDescription,LandLegalClassCode,ImprovementLegalClassCode,PropertyUseCode,PropertyUseDescription,"
          "TaxingDistrictCode,ConstructionYear,FloorLevel,Stories,LivableArea_SqFt,LotSize_SqFt,Rental")


def main() -> None:
    out = D / "parcels"
    out.mkdir(parents=True, exist_ok=True)
    last, part = 0, 0
    while True:
        dest = out / f"part_{part:03d}.parquet"
        if dest.exists():
            last = int(gpd.read_parquet(dest)["OBJECTID"].max())
            part += 1
            continue
        feats = []
        while len(feats) < 40_000:
            for attempt in range(8):
                try:
                    r = requests.get(URL, timeout=180, params={"where": f"PropertyCity='PHOENIX' AND OBJECTID>{last}", "outFields": FIELDS,
                                                               "orderByFields": "OBJECTID", "outSR": 4326, "f": "geojson", "resultRecordCount": 2000})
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
        gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(dest)
        print(f"  {dest.name}: {len(feats):,} parcels (to OBJECTID {last:,})", flush=True)
        part += 1
        if len(feats) < 40_000:
            break



def extra() -> None:
    """A second pass: the parcels in the City's bounding box with another postal city (Laveen, and Phoenix's parts with
    Scottsdale, Glendale, Cave Creek or Tolleson addresses); the builder keeps those inside the City's limits."""
    import json
    from .phoenix import city_limits
    x0, y0, x1, y1 = city_limits().to_crs(4326).total_bounds
    out = D / "parcels_extra"
    out.mkdir(parents=True, exist_ok=True)
    last, part = 0, 0
    while True:
        dest = out / f"part_{part:03d}.parquet"
        if dest.exists():
            last = int(gpd.read_parquet(dest)["OBJECTID"].max())
            part += 1
            continue
        feats = []
        while len(feats) < 40_000:
            for attempt in range(8):
                try:
                    r = requests.get(URL, timeout=180, params={"where": f"PropertyCity<>'PHOENIX' AND OBJECTID>{last}", "outFields": FIELDS,
                                                               "geometry": json.dumps({"xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1}), "geometryType": "esriGeometryEnvelope",
                                                               "inSR": 4326, "spatialRel": "esriSpatialRelIntersects", "orderByFields": "OBJECTID",
                                                               "outSR": 4326, "f": "geojson", "resultRecordCount": 2000})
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
        gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(dest)
        print(f"  extra {dest.name}: {len(feats):,} parcels (to OBJECTID {last:,})", flush=True)
        part += 1
        if len(feats) < 40_000:
            break


if __name__ == "__main__":
    import sys
    extra() if sys.argv[1:] == ["extra"] else main()
