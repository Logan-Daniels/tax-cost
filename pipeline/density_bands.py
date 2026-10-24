"""Does density pay? For every city and region with a homes view, its squares that are mostly housing (houses, and
apartments and condominiums low- and high-rise), banded by homes per hectare, with each band's tax for every dollar of
services (its squares' tax over their cost). Written to the site as src/data/tax-cost/density.json; run by
sync_site.py after the cities are synced.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.density_bands
"""
from __future__ import annotations

import json
from pathlib import Path

from .common import WEB

SITE = Path.home() / "Documents" / "GitHub" / "logan-daniels.com" / "src" / "data" / "tax-cost" / "density.json"
BANDS = [(0, 10), (10, 30), (30, 100), (100, None)]
RES = ("h", "m", "r")


def bands(path: Path) -> dict | None:
    d = json.loads(path.read_text())
    meta = d["meta"]
    if "h" not in meta.get("measures", {}):
        return None
    res = [f["properties"] for f in d["features"] if f["properties"].get("u") in RES and f["properties"].get("h", 0) > 0]
    out = []
    for lo, hi in BANDS:
        b = [r for r in res if r["h"] >= lo and (hi is None or r["h"] < hi)]
        tax, cost = sum(r["t"] for r in b), sum(r["c"] for r in b)
        out.append({"lo": lo, "hi": hi, "squares": len(b), "ratio": tax / cost if cost else None})
    return {"slug": meta["slug"], "name": meta["name"], "region": meta["slug"].startswith("greater-"), "bands": out}  # London's boroughs make it a city with a menu, not a region


def main() -> None:
    rows = [r for r in (bands(p) for p in sorted(WEB.glob("*/grid.geojson"))) if r]
    SITE.write_text(json.dumps({"bands": [list(b) for b in BANDS], "places": rows}, indent=1))
    print(f"density bands for {len(rows)} cities and regions")


if __name__ == "__main__":
    main()
