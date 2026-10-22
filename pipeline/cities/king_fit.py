"""Greater Seattle: fetch every King County city's 2025 annual filing from the State Auditor's Financial Intelligence
Tool (FIT), through its OData API: revenues and spending by fund category and BARS account (Schedule 1), from the
newest published snapshot, and summarise each city's property tax, its governmental-fund spending by function and its
debt service.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.king_fit
"""
from __future__ import annotations

import json
import time

import requests

from ..common import RAW

DIR = RAW / "king"
API = "https://portal.sao.wa.gov/FIT/api"
SNAPSHOT, YEAR = 34, 2025  # the 2025 Filing Milestone Snapshot, revised 30 September 2026
GOVERNMENTAL = 1
PROPERTY_TAX = 7  # BARS 311 (sub account, revenues)
DEBT = (2681, 2757)  # BARS 591 debt repayment and 592 interest (sub accounts, other decreases)


def fetch(mcag: str) -> list[dict]:
    f = DIR / "fit" / f"{mcag}_{YEAR}.json"
    if f.exists():
        return json.loads(f.read_text())
    f.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(6):
        try:
            r = requests.get(f"{API}/Snapshots({SNAPSHOT})/schedule1AggregationsByGovt", timeout=300, headers={"Accept": "application/json"},
                             params={"$filter": f"mcag eq '{mcag}' and year eq {YEAR}"})
            r.raise_for_status()
            rows = r.json()["value"]
            f.write_text(json.dumps(rows))
            return rows
        except (requests.RequestException, ValueError):
            time.sleep(10 * (attempt + 1))
    raise SystemExit(f"FIT failed for {mcag}")


def summarise(rows: list[dict], names: dict[int, str]) -> dict:
    """Property tax (all funds), governmental-fund spending by BARS function (510 to 570) and debt service."""
    def top(r):  # an aggregation row for a whole account, not split by fund, type, element or object
        return r["fund"] is None and r["fundTypeId"] is None and r["elementId"] is None and r["subElementId"] is None and r["expenditureObjectId"] is None
    tax = sum(r["totalAmount"] for r in rows if r["fsSectionId"] == 20 and r["subAccountId"] == PROPERTY_TAX and r["fundCategoryId"] is None and top(r))
    spend = {}
    for r in rows:
        if r["fsSectionId"] == 30 and r["basicAccountId"] is not None and r["subAccountId"] is None and r["fundCategoryId"] == GOVERNMENTAL and top(r):
            spend[names.get(r["basicAccountId"], str(r["basicAccountId"]))] = spend.get(names.get(r["basicAccountId"]), 0) + r["totalAmount"]
    debt = sum(r["totalAmount"] for r in rows if r["fsSectionId"] == 35 and r["subAccountId"] in DEBT and r["fundCategoryId"] == GOVERNMENTAL and top(r))
    return {"property_tax": tax, "spend": spend, "debt": debt}


def main() -> None:
    cities = json.loads((DIR / "kc_cities.json").read_text())["value"]
    det = json.loads((DIR / "snap34.json").read_text())["detail"]
    names = {a["id"]: a["logicalAccount"] for a in det["accountDescriptors"] if a["acctSgmt"] == "BasicAccount"}
    out = {}
    for c in sorted(cities, key=lambda c: c["commonName"]):
        rows = fetch(c["mcag"])
        s = summarise(rows, names) if rows else None
        out[c["mcag"]] = {"name": c["commonName"], "rows": len(rows), **(s or {})}
        if s:
            sp = s["spend"]
            print(f"  {c['commonName']:28s} property tax ${s['property_tax'] / 1e6:7.1f}M | governmental spending ${sum(sp.values()) / 1e6:7.1f}M: "
                  + " ".join(f"{k}:{v / 1e6:.0f}" for k, v in sorted(sp.items())) + f" | debt ${s['debt'] / 1e6:.1f}M")
        else:
            print(f"  {c['commonName']:28s} no {YEAR} filing in the snapshot")
        time.sleep(0.5)
    (DIR / f"fit_summary_{YEAR}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
