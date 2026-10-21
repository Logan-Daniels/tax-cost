"""Copy every city's grid to the site and write one cities.json with their summaries, for the comparison page.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.sync_site
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .common import WEB

SITE = Path.home() / "Documents" / "GitHub" / "logan-daniels.com"
PUBLIC, SRC = SITE / "public" / "data" / "tax-cost", SITE / "src" / "data" / "tax-cost"
CLASSES = {"houses": "Houses (detached and low-rise)", "multi": "Apartments and condominiums", "commercial": "Commercial and downtown",
           "industrial": "Industrial", "public": "Exempt and public land", "vacant": "Vacant land", "other": "Other"}


def main() -> None:
    cities = []
    for d in sorted(p for p in WEB.iterdir() if (p / "summary.json").exists()):
        s = json.loads((d / "summary.json").read_text())
        (PUBLIC / d.name).mkdir(parents=True, exist_ok=True)
        shutil.copy2(d / "grid.geojson", PUBLIC / d.name / "grid.geojson")
        by = {}
        for g in s["groups"]:
            c = by.setdefault(g.get("class", "other"), {"lot_ha": 0.0, "tax": 0.0, "cost": 0.0, "net": 0.0})
            for k in c:
                c[k] += g[k]
        classes = {k: {**v, "ratio": v["tax"] / v["cost"] if v["cost"] else None, "net_ha": v["net"] / v["lot_ha"] if v["lot_ha"] else None}
                   for k, v in by.items() if k in CLASSES}
        cities.append({k: s[k] for k in ("slug", "name", "country", "centre", "year", "currency", "tax_total", "lot_ha", "cells",
                                          "cells_surplus", "cells_deficit", "surplus_total", "median_net", "cost_to_tax", "left_out")}
                      | {"budget": s["budget"], "classes": classes, "groups": s["groups"]})
    cities.sort(key=lambda c: c["name"])  # alphabetical, for the page's lists and the city menu
    SRC.mkdir(parents=True, exist_ok=True)
    (SRC / "cities.json").write_text(json.dumps({"classes": CLASSES, "cities": cities}, indent=1, ensure_ascii=False))
    mb = sum(f.stat().st_size for f in PUBLIC.rglob("*") if f.is_file()) / 1e6
    print(f"{len(cities)} cities synced: {', '.join(c['name'] for c in cities)}; public/data/tax-cost {mb:.1f} MB")


if __name__ == "__main__":
    main()
