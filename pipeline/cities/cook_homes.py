"""Homes for Chicago and Greater Chicago: the Cook County Assessor's residential characteristics (x54s-btds, 2026: each
PIN's class and its apartments), condominium units (3r7i-mrz4, 2026: one PIN a unit) and commercial valuations
(csik-bsws, the reassessed third of the county each year, 2023-2025: apartment buildings of seven units or more, their
key PIN and total units), into data/raw/cook/homes_*.parquet, then each PIN10's dwelling units.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.cook_homes
"""
from __future__ import annotations

import time
from functools import lru_cache

import pandas as pd
import requests

from ..common import RAW

DIR = RAW / "cook"
SOC = "https://datacatalog.cookcountyil.gov/resource/{}.json"
PAGE = 50000
SETS = {"homes_res.parquet": ("x54s-btds", "pin, class, char_apts", "year = 2026"),
        "homes_condo.parquet": ("3r7i-mrz4", "pin, pin10", "year = 2026"),
        "homes_comm.parquet": ("csik-bsws", "keypin, pins, class_es, tot_units, year", "year >= 2023")}


def pull(ds: str, select: str, where: str) -> pd.DataFrame:
    out, off = [], 0
    while True:
        for attempt in range(8):
            try:
                r = requests.get(SOC.format(ds), timeout=600, params={"$select": select, "$where": where, "$limit": PAGE, "$offset": off, "$order": ":id"})
                r.raise_for_status()
                got = r.json()
                break
            except (requests.RequestException, ValueError):
                time.sleep(10 * (attempt + 1))
        else:
            raise SystemExit(f"{ds} failed at {off}")
        out += got
        if len(got) < PAGE:
            return pd.DataFrame(out)
        off += PAGE


RESIDENTIAL_ONE = {"202", "203", "204", "205", "206", "207", "208", "209", "210", "234", "278", "295", "213", "225", "297"}


@lru_cache(maxsize=1)
def homes_by_pin10() -> pd.Series:
    """Dwelling units per PIN10: one for each house class, the recorded apartments for two- to six-unit buildings (211,
    212; two where none are recorded), one for each condominium unit, and an apartment building's total units from its
    latest commercial valuation."""
    res = pd.read_parquet(DIR / "homes_res.parquet")
    cls = res["class"].astype(str).str.replace(r"\.0$", "", regex=True).str[:3]
    apts = pd.to_numeric(res["char_apts"], errors="coerce")
    units = pd.Series(0.0, index=res.index)
    units[cls.isin(RESIDENTIAL_ONE)] = 1.0
    multi = cls.isin(["211", "212"])
    units[multi] = apts[multi].where(apts[multi] > 0, 2.0)
    res_units = units.groupby(res["pin"].astype(str).str.zfill(14).str[:10]).sum()
    con = pd.read_parquet(DIR / "homes_condo.parquet")
    con_units = con["pin"].astype(str).str.zfill(14).str[:10].value_counts().astype(float)
    com = pd.read_parquet(DIR / "homes_comm.parquet")
    com["u"] = pd.to_numeric(com["tot_units"], errors="coerce").fillna(0)
    com = com[com["u"] > 0].sort_values("year").drop_duplicates("keypin", keep="last")
    com_units = com["u"].groupby(com["keypin"].astype(str).str.replace("-", "").str.zfill(14).str[:10]).sum()
    return pd.concat([res_units, con_units, com_units]).groupby(level=0).sum()


def main() -> None:
    for name, (ds, select, where) in SETS.items():
        dest = DIR / name
        if dest.exists():
            print(f"  {name}: already here", flush=True)
            continue
        df = pull(ds, select, where)
        df.to_parquet(dest)
        print(f"  {name}: {len(df):,}", flush=True)
    h = homes_by_pin10()
    print(f"homes: {h.sum():,.0f} on {len(h):,} PIN10s")


if __name__ == "__main__":
    main()
