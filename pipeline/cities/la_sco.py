"""Greater Los Angeles: summarise every LA County city's fiscal 2023-24 annual report to the State Controller (City
Expenditures ju3w-4gxp and City Revenues rrtv-rsj9 on bythenumbers.sco.ca.gov): property tax (secured and unsecured,
supplemental and prior years, the in-lieu VLF, the former redevelopment residuals and pass-throughs, voter-approved
debt levies; not transfer taxes), and current spending in governmental funds by line, sorted into the three ways costs
are spread (DECISIONS.md). Capital outlay, enterprise and internal service funds, public transit and parking (paid for
by sales tax measures and fees) and the former redevelopment agencies' obligations are left out.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.la_sco
"""
from __future__ import annotations

import json

import requests

from ..common import RAW

DIR = RAW / "la"
SCO = "https://bythenumbers.sco.ca.gov/resource/{}.json"
FY = "2024"
STREETS = ("Streets/Highways/Storm Drains", "Street Lighting", "Streets -Trees/Landscaping", "Solid Waste", "Sewers", "Other Transportation",
           "Water", "Other Public Utilities")
EVERY = ("Parks and Recreation", "Golf Courses", "Community Centers and Auditoriums", "Principal Payments", "Interest Payments",
         "Other Debt Service", "Principal and Interest on Short", "Principal Payments on Lease")
OUT = ("Public Transit", "Parking Facility", "Redevelopment")
GOVERNMENTAL = ("General Government and Public Safety", "Transportation and Community Development", "Health and Culture and Leisure",
                "Public Utilities and Other Expenditures", "Debt Service and Capital Outlay")


def get(dataset: str, select: str, where: str, group: str) -> list[dict]:
    r = requests.get(SCO.format(dataset), timeout=600, params={"$select": select, "$where": where, "$group": group, "$limit": 50000})
    r.raise_for_status()
    return r.json()


def way(sub1: str, sub2: str) -> str | None:
    if sub1 == "Capital Outlay" or any(sub2.startswith(o) for o in OUT):
        return None
    if any(sub2.startswith(s) for s in STREETS):
        return "streets"
    if sub1 == "Debt Service" or any(sub2.startswith(s) for s in EVERY):
        return "every_lot"
    return "taxed_lot"


def main() -> None:
    where = f"county='Los Angeles' AND fiscal_year='{FY}'"
    ex = get("ju3w-4gxp", "entity_name, category, subcategory_1, subcategory_2, sum(value) as v", where, "entity_name, category, subcategory_1, subcategory_2")
    rv = get("rrtv-rsj9", "entity_name, line_description, sum(value) as v", where + " AND category='Taxes'", "entity_name, line_description")
    out: dict[str, dict] = {}
    for r in ex:
        if r.get("category") not in GOVERNMENTAL:
            continue
        w = way(r.get("subcategory_1", ""), r.get("subcategory_2", ""))
        if w:
            c = out.setdefault(r["entity_name"], {"streets": 0.0, "every_lot": 0.0, "taxed_lot": 0.0, "property_tax": 0.0})
            c[w] += float(r.get("v") or 0)
    for r in rv:
        d = r.get("line_description", "")
        if "Property Tax" in d and "Transfer" not in d:
            out.setdefault(r["entity_name"], {"streets": 0.0, "every_lot": 0.0, "taxed_lot": 0.0, "property_tax": 0.0})["property_tax"] += float(r.get("v") or 0)
    (DIR / f"sco_summary_{FY}.json").write_text(json.dumps(out, indent=1))
    for name in ("Los Angeles", "Long Beach", "Pasadena", "Santa Monica", "Beverly Hills", "Glendale", "Burbank", "Torrance", "Industry", "Vernon"):
        c = out.get(name)
        if c:
            print(f"  {name:14s} property tax ${c['property_tax'] / 1e6:8.1f}M | streets ${c['streets'] / 1e6:7.1f}M, all lots ${c['every_lot'] / 1e6:7.1f}M, "
                  f"taxed lots ${c['taxed_lot'] / 1e6:8.1f}M")
    print(f"{len(out)} cities; property tax ${sum(c['property_tax'] for c in out.values()) / 1e6:,.0f}M")


if __name__ == "__main__":
    main()
