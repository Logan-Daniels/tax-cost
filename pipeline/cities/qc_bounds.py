"""Each Quebec city's own limits, from its OpenStreetMap administrative boundary (admin_level 8), cached in
data/raw/quebec/osm_boundary_<slug>.geojson. The provincial roll gives each property as a point, and a few points sit
outside their municipality (Laval units placed across the Rivière des Prairies in Pierrefonds), so quebec.py leaves
out units more than 100 m beyond their city's limits.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.qc_bounds
"""
from __future__ import annotations

import json
import time

import geopandas as gpd
import requests
import shapely
from shapely.ops import linemerge, polygonize, unary_union

from . import quebec as Q

MIRRORS = ["https://overpass.private.coffee/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter", "https://overpass-api.de/api/interpreter"]


def boundary(slug: str) -> gpd.GeoSeries:
    f = Q.DIR / f"osm_boundary_{slug}.geojson"
    if not f.exists():
        code, name, (lat, lon) = Q.CITIES[slug]
        q = f'[out:json][timeout:180];relation["boundary"="administrative"]["admin_level"="8"]["name"="{name}"]({lat - 0.6},{lon - 0.9},{lat + 0.6},{lon + 0.9});out geom;'
        for attempt, url in enumerate(MIRRORS * 2):
            try:
                r = requests.post(url, data={"data": q}, timeout=240, headers={"User-Agent": "tax-cost study (logan-daniels.com)"})
                r.raise_for_status()
                rel = r.json()["elements"]
                break
            except Exception:
                time.sleep(5 * (attempt + 1))
        else:
            # no Overpass server answered: the province's own municipal limits (the SDA file quebec.land reads), in degrees
            m = gpd.read_file(Q.SDA_FILE, layer="munic_s", where=f"MUS_CO_GEO = '{code}'").to_crs(4326)
            if m.empty:
                raise RuntimeError(f"no boundary for {name}")
            g = gpd.GeoSeries([m.geometry.union_all()], crs=4326)
            f.write_text(g.to_json())
            return gpd.read_file(f).geometry
        rel = max(rel, key=lambda e: len(e.get("members", [])))
        rings = {"outer": [], "inner": []}
        for m in rel["members"]:
            if m["type"] == "way" and m.get("geometry"):
                rings["inner" if m.get("role") == "inner" else "outer"].append(shapely.LineString([(p["lon"], p["lat"]) for p in m["geometry"]]))
        outer = unary_union(list(polygonize(linemerge(rings["outer"]))))
        inner = unary_union(list(polygonize(linemerge(rings["inner"])))) if rings["inner"] else None
        poly = outer.difference(inner) if inner is not None else outer
        gpd.GeoSeries([poly], crs=4326).to_file(f, driver="GeoJSON")
    return gpd.read_file(f).geometry


def check() -> None:
    import numpy as np
    pts = gpd.read_parquet(Q.DIR / "qc_points.parquet")
    for slug, (code, name, _) in Q.CITIES.items():
        b = boundary(slug).to_crs(Q.CRS).iloc[0]
        p = pts[pts["code_mun"] == code]
        xy = gpd.GeoSeries(shapely.force_2d(p.geometry.values), crs=p.crs).to_crs(Q.CRS).centroid
        d = np.asarray(xy.distance(b))
        out = xy[d > 100].to_crs(4326)
        print(f"{name}: limits {b.area / 1e4:,.0f} ha; {len(xy):,} points, outside by more than 100 m: {int((d > 100).sum())} "
              f"(1 km: {int((d > 1000).sum())}); e.g. {[(round(g.y, 3), round(g.x, 3)) for g in out.values[:4]]}", flush=True)


if __name__ == "__main__":
    check()
