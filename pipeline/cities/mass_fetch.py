"""Greater Boston: fetch the MassGIS property tax parcels (assessor records joined, condominium units as stacked copies
of their building's outline) for each of the MAPC's cities and towns other than Boston, by MassGIS town number (the
same numbering as the Division of Local Services' DOR codes), into data/raw/massachusetts/parcels/T###.parquet.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.mass_fetch
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import pandas as pd
import requests

from ..common import RAW

DIR = RAW / "massachusetts"
LAYER = "https://services1.arcgis.com/hGdibHYSPO59RG1h/arcgis/rest/services/Massachusetts_Property_Tax_Parcels/FeatureServer/0/query"
FIELDS = "TOWN_ID,LOC_ID,POLY_TYPE,TOTAL_VAL,LAND_VAL,BLDG_VAL,USE_CODE,UNITS,STORIES,FY"


def towns() -> dict[int, str]:
    """The MAPC's 101 cities and towns, by DOR code (= MassGIS TOWN_ID)."""
    names = json.loads((DIR / "mapc_101.json").read_text())
    codes = {n.strip().lower(): int(c) for c, n in json.loads((DIR / "dls_options.json").read_text())["munis"]}
    alias = {"manchester-by-the-sea": "manchester by the sea"}
    return {codes[alias.get(n.lower(), n.lower())]: n for n in names}


def fetch_town(tid: int) -> int:
    dest = DIR / "parcels" / f"T{tid:03d}.parquet"
    if dest.exists():
        return -1
    feats, off = [], 0
    while True:
        for attempt in range(8):
            try:
                r = requests.get(LAYER, timeout=300, params={"where": f"TOWN_ID={tid}", "outFields": FIELDS, "outSR": 4326, "f": "geojson",
                                                              "orderByFields": "OBJECTID", "resultOffset": off, "resultRecordCount": 2000})
                r.raise_for_status()
                d = r.json()
                if "features" not in d:
                    raise ValueError("no features")
                break
            except (requests.RequestException, ValueError):
                time.sleep(5 * (attempt + 1))
        else:
            raise SystemExit(f"town {tid} failed at offset {off}")
        feats += d["features"]
        if len(d["features"]) < 2000:
            break
        off += 2000
    g = gpd.GeoDataFrame.from_features(feats, crs=4326) if feats else gpd.GeoDataFrame(pd.DataFrame(columns=FIELDS.split(",")), geometry=[], crs=4326)
    dest.parent.mkdir(parents=True, exist_ok=True)
    g.to_parquet(dest)
    return len(g)


def main() -> None:
    ts = {t: n for t, n in towns().items() if n != "Boston"}
    with ThreadPoolExecutor(6) as ex:
        for (t, n), k in zip(ts.items(), ex.map(fetch_town, ts)):
            print(f"  {n} (T{t:03d}): {'already here' if k < 0 else f'{k:,} features'}", flush=True)


if __name__ == "__main__":
    main()
