"""Blank areas inside each place's map: the holes in its squares (enclosed land the map has no lots for) and, for a
city that is also a member of a region in the study, which of the region's municipalities fill them. Writes
data/web/gaps_found.json, the evidence for the curated data/gaps.json, which sync_site copies to the site.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.gaps [slug ...]
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import shapely

from .common import WEB

MIN_HA = 15  # holes smaller than 15 squares are streets, rail lines and the like
ALIAS = {"Baltimore": "Baltimore City", "Washington": "District of Columbia"}


def load(slug: str):
    g = json.loads((WEB / slug / "grid.geojson").read_text())
    rings = [f["geometry"]["coordinates"][0] for f in g["features"]]
    mn = np.array([f["properties"].get("mn", "") for f in g["features"]])
    return g["meta"], rings, mn


def holes(rings: list, lat0: float) -> list[dict]:
    polys = shapely.polygons([np.asarray(r) for r in rings])
    u = shapely.union_all(shapely.buffer(polys, 2e-5, join_style="mitre"))
    k = math.cos(math.radians(lat0)) * 111320 * 110574 / 1e4  # hectares per square degree here
    out = []
    for part in getattr(u, "geoms", [u]):
        for ring in part.interiors:
            h = shapely.Polygon(ring)
            ha = h.area * k
            if ha >= MIN_HA:
                c = h.representative_point()
                out.append({"ha": round(ha), "lat": round(c.y, 4), "lon": round(c.x, 4), "poly": h})
    return sorted(out, key=lambda x: -x["ha"])


def main(slugs: list[str]) -> None:
    summaries = {d.name: json.loads((d / "summary.json").read_text()) for d in WEB.iterdir() if (d / "summary.json").exists()}
    regions = {s: v for s, v in summaries.items() if v.get("region")}
    found = json.loads((WEB / "gaps_found.json").read_text()) if (WEB / "gaps_found.json").exists() else {}
    for slug in slugs or sorted(summaries):
        s = summaries[slug]
        if s.get("region") and slug not in ("greater-montreal", "greater-quebec", "london", "greater-manchester", "west-midlands", "merseyside", "west-yorkshire", "south-yorkshire", "west-of-england"):
            continue  # the US regions take their incorporated municipalities only: their holes are unincorporated land
        meta, rings, _ = load(slug)
        hs = holes(rings, meta["centre"][0])
        entry = {"holes": len(hs), "holes_ha": sum(h["ha"] for h in hs), "biggest": [{k: h[k] for k in ("ha", "lat", "lon")} for h in hs[:25]]}
        name = ALIAS.get(s["name"], s["name"])
        home = next((r for r, v in regions.items() if any(m["name"] == name for m in v["members"])), None)
        if home and hs and not s.get("region"):  # which of the region's other municipalities fill this city's holes
            rmeta, rrings, rmn = load(home)
            code = next(m["code"] for m in regions[home]["members"] if m["name"] == name)
            names = {m["code"]: m["name"] for m in regions[home]["members"]}
            cx = np.array([sum(p[0] for p in r[:4]) / 4 for r in rrings]); cy = np.array([sum(p[1] for p in r[:4]) / 4 for r in rrings])
            fill = {}
            for h in hs:
                inside = shapely.contains_xy(h["poly"], cx, cy) & (rmn != code)
                for c, n in zip(*np.unique(rmn[inside], return_counts=True)):
                    fill[names.get(c, c)] = fill.get(names.get(c, c), 0) + int(n)
            entry |= {"region": home, "filled_by": dict(sorted(fill.items(), key=lambda kv: -kv[1])),
                      "filled_ha": sum(fill.values()), "unfilled": [{k: h[k] for k in ("ha", "lat", "lon")} for h in hs
                                                                   if not (shapely.contains_xy(h["poly"], cx, cy) & (rmn != code)).any()][:15]}
        found[slug] = entry
        print(f"{slug}: {entry['holes']} holes, {entry['holes_ha']:,} ha" + (f"; filled by {len(entry.get('filled_by', {}))} of {home}'s members ({entry.get('filled_ha', 0):,} squares)" if home else ""), flush=True)
    (WEB / "gaps_found.json").write_text(json.dumps(found, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
