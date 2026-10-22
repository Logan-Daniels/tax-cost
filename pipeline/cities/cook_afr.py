"""Greater Chicago: summarise every Cook County municipality's annual financial report for fiscal 2024 (the Illinois
Comptroller's database, exported with mdbtools): property tax (201) in all funds, and spending in governmental funds
(general, special revenue, capital projects and debt service) by function, sorted into the three ways costs are
spread (DECISIONS.md): streets (255a streets, 255e other public works, 275 environment: sewers and refuse), all lots
(257 culture and recreation, 259 debt) and taxed lots (251 general government, 252 public safety, 253 corrections,
254 judiciary, 256 social services, 258 housing, 260 other). Airports and parking (255b to d), utilities (271),
depreciation (272) and capital outlay (280) are left out.

    cd data/raw/cook && unzip data2024.zip && for t in UnitData Expenditures Revenues; do mdb-export data2024.accdb $t > fy24_$t.csv; done
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.cook_afr
"""
from __future__ import annotations

import json

import pandas as pd

from ..common import RAW

DIR = RAW / "cook"
FY = "2024"
GOVERNMENTAL = ["GN", "SR", "CP", "DS"]
ALL_FUNDS = ["GN", "SR", "CP", "DS", "EP", "TS", "FD", "DP", "OT"]
WAYS = {"streets": ["255a", "255e", "275t"], "every_lot": ["257t", "259t"], "taxed_lot": ["251t", "252t", "253t", "254t", "256t", "258t", "260t"]}


def main() -> None:
    u = pd.read_csv(DIR / f"fy{FY[2:]}_UnitData.csv", dtype=str)
    towns = u[(u["County"] == "Cook") & u["Description"].isin(["Village", "City", "Town"])]
    e = pd.read_csv(DIR / f"fy{FY[2:]}_Expenditures.csv", dtype=str)
    r = pd.read_csv(DIR / f"fy{FY[2:]}_Revenues.csv", dtype=str)
    for d in (e, r):
        for c in ALL_FUNDS:
            d[c] = pd.to_numeric(d.get(c), errors="coerce").fillna(0)
    out = {}
    for _, t in towns.sort_values("UnitName").iterrows():
        ex = e[(e["Code"] == t["Code"]) & (e["FY"] == FY)].set_index("Category")
        rv = r[(r["Code"] == t["Code"]) & (r["FY"] == FY)].set_index("Category")
        if ex.empty:
            continue
        gov = ex[GOVERNMENTAL].sum(axis=1)
        ways = {w: float(sum(gov.get(c, 0) for c in cs)) for w, cs in WAYS.items()}
        tax = float(rv.loc[rv.index.str.startswith("201"), ALL_FUNDS].sum().sum()) if not rv.empty else 0.0
        out[t["Code"]] = {"name": t["UnitName"], "kind": t["Description"], "property_tax": tax, **ways,
                          "by_function": {c: float(v) for c, v in gov.items() if c.endswith("t") or c in ("255a", "255e")}}
        print(f"  {t['Description'][:7]:7s} {t['UnitName'][:26]:26s} property tax ${tax / 1e6:8.1f}M | streets ${ways['streets'] / 1e6:7.1f}M, "
              f"all lots ${ways['every_lot'] / 1e6:7.1f}M, taxed lots ${ways['taxed_lot'] / 1e6:8.1f}M")
    (DIR / f"afr_summary_{FY}.json").write_text(json.dumps(out, indent=1))
    print(f"{len(out)} municipalities; property tax ${sum(v['property_tax'] for v in out.values()) / 1e6:,.0f}M")


if __name__ == "__main__":
    main()
