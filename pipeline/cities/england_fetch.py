"""Downloads for English city regions beyond London (the national files, council tax, the rating list, the budgets, the
postcodes and census households, are London's, under data/raw/london): each region's 2021 census output areas (ONS,
by its bounding box, as london_fetch does) and its OpenStreetMap extract (Geofabrik).

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.england_fetch greater-manchester west-midlands
"""
from __future__ import annotations

import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import requests

from ..common import RAW

OA = "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/OA_2021_EW_BGC_V2_RUC/FeatureServer/0/query"
REGIONS = {
    "greater-manchester": {"box": "-2.74,53.32,-1.90,53.69", "osm": "https://download.geofabrik.de/europe/united-kingdom/england/greater-manchester/greater-manchester-latest-free.shp.zip"},
    "west-midlands": {"box": "-2.22,52.34,-1.42,52.67", "osm": "https://download.geofabrik.de/europe/united-kingdom/england/west-midlands/west-midlands-latest-free.shp.zip"},
    "merseyside": {"box": "-3.21,53.29,-2.56,53.71", "osm": "https://download.geofabrik.de/europe/united-kingdom/england/merseyside/merseyside-latest-free.shp.zip"},
    "west-yorkshire": {"box": "-2.19,53.51,-1.18,53.97", "osm": "https://download.geofabrik.de/europe/united-kingdom/england/west-yorkshire/west-yorkshire-latest-free.shp.zip"},
    "south-yorkshire": {"box": "-1.83,53.29,-0.85,53.67", "osm": "https://download.geofabrik.de/europe/united-kingdom/england/south-yorkshire/south-yorkshire-latest-free.shp.zip"},
    "west-of-england": {"box": "-2.86,51.26,-2.24,51.64", "osm": [f"https://download.geofabrik.de/europe/united-kingdom/england/{c}/{c}-latest-free.shp.zip"
                                                                  for c in ("bristol", "somerset", "gloucestershire")]},  # Geofabrik splits it by county
}


def fetch(slug: str) -> None:
    spec, d = REGIONS[slug], RAW / slug
    d.mkdir(parents=True, exist_ok=True)
    box = {"geometry": spec["box"], "geometryType": "esriGeometryEnvelope", "inSR": 4326, "spatialRel": "esriSpatialRelIntersects"}
    if not (d / "oa2021.parquet").exists():
        total = requests.get(OA, timeout=120, params={"where": "1=1", **box, "returnCountOnly": "true", "f": "json"}).json()["count"]

        def get(off):
            for attempt in range(8):
                try:
                    r = requests.get(OA, timeout=240, params={"where": "1=1", **box, "outFields": "OA21CD,LSOA21CD,LSOA21NM", "outSR": 27700,
                                                              "f": "geojson", "orderByFields": "FID", "resultOffset": off, "resultRecordCount": 2000})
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
        g = gpd.GeoDataFrame.from_features(feats, crs=27700)
        g.to_parquet(d / "oa2021.parquet")
        print(f"{slug}: {len(g):,} output areas")
    urls = spec["osm"] if isinstance(spec["osm"], list) else [spec["osm"]]
    for i, url in enumerate(urls):  # a region Geofabrik splits gets several extracts: <slug>-osm-1.shp.zip and on
        osm = d / (f"{slug}-osm.shp.zip" if len(urls) == 1 else f"{slug}-osm-{i + 1}.shp.zip")
        if osm.exists():
            continue
        with requests.get(url, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(osm, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        if not zipfile.is_zipfile(osm):  # an error page, not the extract
            osm.unlink()
            raise SystemExit(f"{slug}: the OpenStreetMap download wasn't a zip file; check {url}")
        print(f"{slug}: OpenStreetMap extract {osm.name}, {osm.stat().st_size / 1e6:,.0f} MB", flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:] or list(REGIONS):
        fetch(s)
