"""The Census of Governments' 2022 individual unit file (www2.census.gov/programs-surveys/gov-finances/tables/2022/
2022_Individual_Unit_File.zip, in data/raw/census_gov/): each local government's spending by item, used to split a city's
costs between the study's three ways of placing them where no state publishes city finances by function (Arizona).

Items (the file's technical documentation): highways (E44, E45) along the streets; parks and recreation (E61) and
interest on general debt (I89) over every lot; police, fire, courts, administration, libraries, health, housing and the
rest (E04, E05, E23, E24, E25, E29, E31, E32, E50, E52, E59, E60, E62, E66, E77, E79, E89) over taxed lots with
buildings; utilities, airports, transit, hospitals and education left out.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.census_gov 04 013 data/raw/maricopa/member_costs_census2022.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .common import RAW

D = RAW / "census_gov" / "2022_Individual_Unit_files"
POOL = {"streets": {"E44", "E45"}, "every_lot": {"E61", "I89"},
        "taxed_lot": {"E04", "E05", "E23", "E24", "E25", "E29", "E31", "E32", "E50", "E52", "E59", "E60", "E62", "E66", "E77", "E79", "E89"}}


def municipal_splits(state: str, county: str) -> dict:
    """Each municipality of one county, keyed by its Census place GEOID (state + place code), with its 2022 spending
    in the three pools (dollars)."""
    lines = [ln for ln in open(D / "Fin_PID_2022.txt", encoding="latin-1") if ln[:2] == state and ln[2] == "2" and ln[3:6] == county]
    ref = next(ln for ln in open(D / "Fin_PID_2022.txt", encoding="latin-1") if ln.startswith("042013207536"))  # Phoenix: place 55000
    at = ref.find("55000")
    units = {ln[:12]: {"name": ln[12:76].strip(), "place": ln[at:at + 5]} for ln in lines}
    amt = {u: {k: 0.0 for k in POOL} for u in units}
    for ln in open(D / "2022FinEstDAT_07152026modp.txt", encoding="latin-1"):
        u = ln[:12]
        if u in amt:
            for k, items in POOL.items():
                if ln[12:15] in items:
                    amt[u][k] += float(ln[15:27]) * 1000
    return {state + v["place"]: {"name": v["name"], "census_id": u, **{k: round(x) for k, x in amt[u].items()}} for u, v in units.items()}


if __name__ == "__main__":
    st, co, out = sys.argv[1:4]
    res = municipal_splits(st, co)
    Path(out).write_text(json.dumps(res, indent=1))
    print(f"{len(res)} municipalities written to {out}")
