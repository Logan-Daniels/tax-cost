"""Chicago's floor space by use from the Cook County Assessor's open data (datacatalog.cookcountyil.gov): residential
building characteristics (x54s-btds, 2026: building square feet by PIN), condominium unit characteristics (3r7i-mrz4,
2026: unit square feet, parking spaces, common areas) and commercial valuation data (csik-bsws, 2024, the City's
reassessment year: each property's use, gross building area, approximate commercial area in apartment buildings and
parking area, by key PIN and its PINs). The City's townships are 70 to 77.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.cook_floor_fetch
"""
from __future__ import annotations

import time

import pandas as pd
import requests

from ..common import RAW

D = RAW / "chicago" / "floor"
API = "https://datacatalog.cookcountyil.gov/resource/{}.json"
TOWNS = "('70','71','72','73','74','75','76','77')"
SETS = {
    "residential": ("x54s-btds", f"year=2026 AND township_code in {TOWNS}", "pin,class,char_bldg_sf,char_apts"),
    "condos": ("3r7i-mrz4", f"year=2026 AND township_code in {TOWNS}", "pin,pin10,class,char_unit_sf,is_parking_space,is_common_area,bldg_is_mixed_use"),
    "commercial": ("csik-bsws", "year=2024 AND township in ('West Chicago','Jefferson','Lake','Lake View','Hyde Park','South Chicago','North Chicago','Rogers Park')",
                   "keypin,pins,sheet,property_type_use,bldgsf,gross_building_area,aprx_comm_sf,parkingsf,tot_units,class_es"),
}


def get(dataset: str, where: str, select: str) -> pd.DataFrame:
    rows, off = [], 0
    while True:
        for attempt in range(6):
            try:
                r = requests.get(API.format(dataset), timeout=180, params={"$select": select, "$where": where, "$limit": 50000, "$offset": off, "$order": ":id"})
                r.raise_for_status()
                page = r.json()
                break
            except (requests.RequestException, ValueError):
                time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f"{dataset} failed at offset {off}")
        rows += page
        print(f"  {dataset}: {len(rows):,}", flush=True)
        if len(page) < 50000:
            return pd.DataFrame(rows)
        off += 50000


def main() -> None:
    D.mkdir(parents=True, exist_ok=True)
    for name, (ds, where, select) in SETS.items():
        f = D / f"{name}.parquet"
        if not f.exists():
            get(ds, where, select).to_parquet(f)


if __name__ == "__main__":
    main()
