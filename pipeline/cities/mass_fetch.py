"""Greater Boston: fetch the MassGIS property tax parcels (assessor records joined, condominium units as stacked copies
of their building's outline) for each of the MAPC's cities and towns other than Boston, by MassGIS town number (the
same numbering as the Division of Local Services' DOR codes): each town's zip from MassGIS's download bucket, into
data/raw/massachusetts/zips/M###.zip (paging the feature layer managed a town every few minutes).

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


BUCKET = "https://s3.us-east-1.amazonaws.com/download.massgis.digital.mass.gov/"


def keys() -> list[str]:
    """Every town's shapefile zip in MassGIS's download bucket (L3_SHP_M###_NAME.zip), from its public listing."""
    import re
    out, token = [], None
    while True:
        params = {"list-type": "2", "prefix": "shapefiles/l3parcels/L3_SHP_M", "max-keys": "1000", **({"continuation-token": token} if token else {})}
        t = requests.get(BUCKET, params=params, timeout=120).text
        out += re.findall(r"<Key>([^<]+)</Key>", t)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", t)
        if not m:
            return out
        token = m.group(1)


def fetch_town(tid: int, all_keys: list[str]) -> int:
    """A town's zip (its TaxPar polygons and Assess table), much faster than paging the feature layer."""
    dest = DIR / "zips" / f"M{tid:03d}.zip"
    if dest.exists():
        return -1
    key = next(k for k in all_keys if k.split("/")[-1].startswith(f"L3_SHP_M{tid:03d}_"))
    for attempt in range(6):
        try:
            r = requests.get(BUCKET + key, timeout=600)
            r.raise_for_status()
            break
        except requests.RequestException:
            time.sleep(10 * (attempt + 1))
    else:
        raise SystemExit(f"town {tid} failed")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)
    return len(r.content)


def main() -> None:
    ts = {t: n for t, n in towns().items() if n != "Boston"}
    all_keys = keys()
    with ThreadPoolExecutor(6) as ex:
        for (t, n), k in zip(ts.items(), ex.map(lambda t: fetch_town(t, all_keys), ts)):
            print(f"  {n} (M{t:03d}): {'already here' if k < 0 else f'{k / 1e6:.1f} MB'}", flush=True)


if __name__ == "__main__":
    main()
