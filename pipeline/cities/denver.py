"""Denver: every parcel's 2025 City and County of Denver property tax (payable in 2026): its local taxable assessed
value (Colorado now assesses separately for local governments and for schools) times the City and County's
direct rate, 26.328 mills for 2025 (Denver's financial statements, as reported), on the City's parcels (condominium
units drawn as copies of their building's lot are grouped by outline), against the City's 2026 budget, spread as in
DECISIONS.md.

    ~/Documents/GitHub/road-danger/.venv/bin/python -c "from pipeline.cities.denver import fetch; fetch()"   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.denver
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import requests

from ..common import RAW

SLUG, CRS = "denver", 32613  # WGS 84 / UTM zone 13N
DIR = RAW / SLUG
LAYER = "https://services1.arcgis.com/zdB7qR0BtYrg0Xpl/arcgis/rest/services/ODC_PROP_PARCELS_A/FeatureServer/245/query"
FIELDS = ("SCHEDNUM,PROP_CLASS,D_CLASS,D_CLASS_CN,ZONE_10,APPRAISED_LAND_VALUE,APPRAISED_IMP_VALUE,APPRAISED_TOTAL_VALUE,"
          "TAXABLE_AMT_LOCAL,EXEMPT_AMT_LOCAL,LAND_AREA,TOT_UNITS,RES_ORIG_YEAR_BUILT,COM_ORIG_YEAR_BUILT")
MILLS = 26.328  # City and County of Denver direct rate, tax year 2025


def fetch() -> gpd.GeoDataFrame:
    f = DIR / "parcels.parquet"
    if f.exists():
        return gpd.read_parquet(f)
    DIR.mkdir(parents=True, exist_ok=True)
    total = requests.get(LAYER, timeout=120, params={"where": "1=1", "returnCountOnly": "true", "f": "json"}).json()["count"]

    def get(off):
        for attempt in range(8):
            try:
                r = requests.get(LAYER, timeout=240, params={"where": "1=1", "outFields": FIELDS, "outSR": 4326, "f": "geojson",
                                                              "orderByFields": "OBJECTID", "resultOffset": off, "resultRecordCount": 2000})
                r.raise_for_status()
                got = r.json().get("features")
                if got is None:
                    raise ValueError("no features")
                return got
            except Exception:
                time.sleep(4 * (attempt + 1))
        raise SystemExit(f"failed at offset {off}")

    with ThreadPoolExecutor(5) as ex:
        feats = [x for got in ex.map(get, range(0, total, 2000)) for x in got]
    g = gpd.GeoDataFrame.from_features(feats, crs=4326)
    g.to_parquet(f)
    print(f"Denver: {len(g):,} parcels fetched")
    return g
