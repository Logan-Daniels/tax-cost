"""Copy every city's grid to the site and write one cities.json with their summaries, for the comparison page.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.sync_site
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

from .common import WEB

SITE = Path.home() / "Documents" / "GitHub" / "logan-daniels.com"
PUBLIC, SRC = SITE / "public" / "data" / "tax-cost", SITE / "src" / "data" / "tax-cost"
LIMIT = 20_000_000  # bytes per grid file on the site
CLASSES = {"houses": "Houses (detached and low-rise)", "multi": "Apartments and condominiums", "commercial": "Commercial and downtown",
           "industrial": "Industrial", "public": "Exempt and public land", "vacant": "Vacant land", "other": "Other"}


def classes(groups: list[dict]) -> dict:
    """The groups' land, tax, cost and balance summed by the map's land-use classes."""
    by = {}
    for g in groups:
        c = by.setdefault(g.get("class", "other"), {"lot_ha": 0.0, "tax": 0.0, "cost": 0.0, "net": 0.0})
        for k in c:
            c[k] += g[k]
    return {k: {**v, "ratio": v["tax"] / v["cost"] if v["cost"] else None, "net_ha": v["net"] / v["lot_ha"] if v["lot_ha"] else None}
            for k, v in by.items() if k in CLASSES}


def main() -> None:
    cities = []
    for d in sorted(p for p in WEB.iterdir() if (p / "summary.json").exists()):
        s = json.loads((d / "summary.json").read_text())
        dst = PUBLIC / d.name
        dst.mkdir(parents=True, exist_ok=True)
        for old in dst.glob("grid-*.geojson"):
            old.unlink()
        src = d / "grid.geojson"
        if src.stat().st_size <= LIMIT:
            shutil.copy2(src, dst / "grid.geojson")
        else:  # Cloudflare serves files up to 25 MiB: split big grids into parts, the first carrying the metadata
            g = json.loads(src.read_text())
            n = math.ceil(src.stat().st_size / LIMIT)
            feats, size = g["features"], math.ceil(len(g["features"]) / n)
            g["meta"]["parts"] = n
            (dst / "grid.geojson").write_text(json.dumps({**g, "features": feats[:size]}, separators=(",", ":")))
            for i in range(1, n):
                (dst / f"grid-{i}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats[i * size:(i + 1) * size]},
                                                                  separators=(",", ":")))
        entry = {k: s[k] for k in ("slug", "name", "country", "centre", "year", "currency", "tax_total", "lot_ha", "cells",
                                   "cells_surplus", "cells_deficit", "surplus_total", "median_net", "cost_to_tax", "left_out")}
        entry |= {"budget": s["budget"], "classes": classes(s["groups"]), "groups": s["groups"]}
        if s.get("region"):  # a metro region: one map, its municipalities' own summaries for the map's municipality menu
            extra = ("council_tax", "business_rates", "cost_total", "net_total")  # London's authorities, scaled together
            entry |= {"region": True, "in_tables": bool(s.get("in_tables")), "members": [{"code": m["code"], "name": m["name"], "box": m["box"], "tax_total": m["tax_total"],
                                                   "lot_ha": m["lot_ha"], "classes": classes(m["groups"]), **{k: m[k] for k in extra if k in m}}
                                                  for m in s["members"]]}
        cities.append(entry)
    cities.sort(key=lambda c: c["name"])  # alphabetical, for the page's lists and the city menu
    SRC.mkdir(parents=True, exist_ok=True)
    (SRC / "cities.json").write_text(json.dumps({"classes": CLASSES, "cities": cities}, indent=1, ensure_ascii=False))
    mb = sum(f.stat().st_size for f in PUBLIC.rglob("*") if f.is_file()) / 1e6
    print(f"{len(cities)} cities and regions synced: {', '.join(c['name'] for c in cities)}; public/data/tax-cost {mb:.1f} MB")
    shutil.copy2(WEB.parent / "gaps.json", SRC / "gaps.json")  # the blank areas on each map (curated, checked by pipeline.gaps)
    from . import density_bands
    density_bands.main()  # the page's "Does density pay?" table
    from . import places_csv
    places_csv.main()  # the page's downloadable spreadsheet of every place


if __name__ == "__main__":
    main()
