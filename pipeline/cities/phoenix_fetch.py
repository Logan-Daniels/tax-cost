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



NEARBY = ",".join(f"'{c}'" for c in ("LAVEEN", "SCOTTSDALE", "GLENDALE", "CAVE CREEK", "TOLLESON", "PEORIA", "NEW RIVER", "PARADISE VALLEY",
                                      "AVONDALE", "TEMPE", "CHANDLER", "SUN CITY", "EL MIRAGE", "YOUNGTOWN", "SURPRISE", "GUADALUPE",
                                      "UNINCORPORATED MARICOPA COUNTY", "CAREFREE", "LITCHFIELD PARK"))


def extra() -> None:
    """A second pass (the service refuses a spatial filter with paging): parcels with the other postal cities found in the
    City's bounding box (Laveen, and Phoenix's parts with
    Scottsdale, Glendale, Cave Creek or Tolleson addresses); the builder keeps those inside the City's limits."""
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
                    r = requests.get(URL, timeout=180, params={"where": f"PropertyCity IN ({NEARBY}) AND OBJECTID>{last}", "outFields": FIELDS,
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
        print(f"  extra {dest.name}: {len(feats):,} parcels (to OBJECTID {last:,})", flush=True)
        part += 1
        if len(feats) < 40_000:
            break


if __name__ == "__main__":
    import sys
    extra() if sys.argv[1:] == ["extra"] else main()
