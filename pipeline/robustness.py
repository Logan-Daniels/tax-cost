"""How much do the findings depend on the rules for placing costs? Rebuilds a sample of cities with the whole budget
placed one way instead of the study's three (streets by frontage, parks and debt over all land, the rest over taxed
buildings): all of it by street frontage, all over all land by area, or all over taxed buildings by area. Each city's
own builder runs unchanged, with its spread() given one pool and its outputs written under data/robustness/<rule>/,
never data/web; "baseline" reruns the study's own rules as a check on the harness.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.robustness run <rule> [city ...]
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.robustness summarise   # data/robustness.json, and the site's copy
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

from .common import WEB, spread as base_spread

CITIES = ["montreal", "calgary", "vancouver", "chicago", "boston", "seattle"]
RULES = ["baseline", "streets", "every_lot", "taxed_lot"]  # the study's own, then the whole budget one way
OUT = WEB.parent / "robustness"
SITE = Path.home() / "Documents" / "GitHub" / "logan-daniels.com" / "src" / "data" / "tax-cost" / "robustness.json"


def run(rule: str, cities: list[str]) -> None:
    for city in cities:
        M = importlib.import_module(f"pipeline.cities.{city}")
        old = (M.spread, M.WEB)
        if rule != "baseline":
            M.spread = lambda lots, streets, budget, _r=rule: base_spread(lots, streets, {k: (sum(budget.values()) if k == _r else 0.0) for k in ("streets", "every_lot", "taxed_lot")})
        M.WEB = OUT / rule
        try:
            M.build()
            print(f"robustness: {city} under {rule} done", flush=True)
        finally:
            M.spread, M.WEB = old


def measures(path: Path) -> dict:
    from .density_bands import bands
    from .sync_site import classes
    s = json.loads((path / "summary.json").read_text())
    cls = classes(s["groups"])
    b = bands(path / "grid.geojson")
    ok = [x for x in (b or {}).get("bands", []) if x["ratio"] is not None and x["squares"] >= 30]
    return {"share": s["cells_surplus"] / s["cells"], "houses": cls.get("houses", {}).get("ratio"), "multi": cls.get("multi", {}).get("ratio"),
            "commercial": cls.get("commercial", {}).get("ratio"), "sparse": ok[0]["ratio"] if ok else None, "dense": ok[-1]["ratio"] if len(ok) > 1 else None,
            "sparse_band": [ok[0]["lo"], ok[0]["hi"]] if ok else None, "dense_band": [ok[-1]["lo"], ok[-1]["hi"]] if len(ok) > 1 else None}


def summarise() -> None:
    out = {"rules": RULES, "cities": {}}
    for city in CITIES:
        name = json.loads((WEB / city / "summary.json").read_text())["name"]
        out["cities"][city] = {"name": name, **{r: measures(OUT / r / city) for r in RULES if (OUT / r / city / "summary.json").exists()}}
    (WEB.parent / "robustness.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    SITE.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for city, d in out["cities"].items():
        print(city, {r: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d[r].items() if k in ("share", "houses", "commercial", "sparse", "dense")} for r in RULES if r in d})


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3:] or CITIES)
    else:
        summarise()
