"""Greater Baltimore: fetch the State Department of Assessments and Taxation's parcel points (MD iMAP's Maryland
Property Data, Parcel Points) for the counties around Baltimore City, by OBJECTID range (a county at a time, the
server's page of 2,000), into data/raw/maryland/points/<JURSCODE>.parquet.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.md_fetch
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import requests

from ..common import RAW

DIR = RAW / "maryland" / "points"
LAYER = "https://mdgeodata.md.gov/imap/rest/services/PlanningCadastre/MD_PropertyData/MapServer/0/query"
FIELDS = "JURSCODE,ACCTID,LU,DESCLU,RESITYP,ACRES,LANDAREA,LUOM,NFMLNDVL,NFMIMPVL,NFMTTLVL,EXCLASS,BLDG_STORY,BLDG_UNITS,PTYPE,CIUSE"
COUNTIES = {"ANNE": "Anne Arundel", "BACO": "Baltimore County", "CARR": "Carroll", "HARF": "Harford", "HOWA": "Howard", "QUEE": "Queen Anne's",
            "MONT": "Montgomery", "PRIN": "Prince George's"}
UA = {"User-Agent": "Mozilla/5.0 (tax-cost research, logan-daniels.com)"}


def get(where: str) -> list[dict]:
    for attempt in range(8):
        try:
            r = requests.get(LAYER, timeout=300, headers=UA, params={"where": where, "outFields": FIELDS, "outSR": 4326, "f": "geojson"})
            r.raise_for_status()
            d = r.json()
            if "features" not in d:
                raise ValueError("no features")
            if d.get("exceededTransferLimit"):
                raise SystemExit(f"over the page size: {where}")
            return d["features"]
        except (requests.RequestException, ValueError):
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"failed: {where}")


def county(code: str) -> int:
    dest = DIR / f"{code}.parquet"
    if dest.exists():
        return -1
    st = requests.get(LAYER, timeout=120, headers=UA, params={"where": f"JURSCODE='{code}'", "f": "json", "outStatistics": json.dumps(
        [{"statisticType": "min", "onStatisticField": "OBJECTID", "outStatisticFieldName": "lo"},
         {"statisticType": "max", "onStatisticField": "OBJECTID", "outStatisticFieldName": "hi"}])}).json()["features"][0]["attributes"]
    starts = range(st["lo"], st["hi"] + 1, 2000)
    with ThreadPoolExecutor(8) as ex:
        feats = [f for got in ex.map(lambda lo: get(f"JURSCODE='{code}' AND OBJECTID >= {lo} AND OBJECTID < {lo + 2000}"), starts) for f in got]
    DIR.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame.from_features(feats, crs=4326).to_parquet(dest)
    return len(feats)


if __name__ == "__main__":
    for c, name in COUNTIES.items():
        print(f"  {name}: {county(c):,} parcel points", flush=True)
