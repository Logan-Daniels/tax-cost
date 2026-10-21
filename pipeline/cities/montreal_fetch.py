"""Download Montréal's municipal tax files, one per borough (every account's tax lines, several years each), and keep
each account's municipal taxes for one year, summed by account and by kind of tax, in one small Parquet file.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.montreal_fetch
"""
from __future__ import annotations

import json
import urllib.request

import pandas as pd
import requests

from ..common import RAW

YEAR = 2026
DIR = RAW / "montreal"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"}
API = "https://donnees.montreal.ca/api/3/action/package_show?id=taxes-municipales"


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    out = DIR / f"taxes_{YEAR}.parquet"
    pkg = requests.get(API, headers=UA, timeout=60).json()["result"]
    parts = []
    for res in pkg["resources"]:
        url = res["url"]
        tmp = DIR / "borough.csv"
        with requests.get(url, headers=UA, stream=True, timeout=900) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        kept = []
        for chunk in pd.read_csv(tmp, chunksize=500_000, low_memory=False, encoding="utf-8-sig",
                                 usecols=["ARRONDISSEMENT", "ANNEE_EXERCICE", "ID_CUM", "NO_COMPTE", "CODE_DESCR_LONGUE", "DESCR_LONGUE",
                                          "VAL_IMPOSABLE", "MONTANT_DETAIL"]):
            kept.append(chunk[chunk["ANNEE_EXERCICE"] == YEAR])
        d = pd.concat(kept)
        years = sorted(pd.read_csv(tmp, usecols=["ANNEE_EXERCICE"])["ANNEE_EXERCICE"].unique().tolist())
        parts.append(d)
        print(f"  {res.get('name', '')[:60]}: {len(d):,} tax lines in {YEAR} (years in file {years[0]}-{years[-1]}), "
              f"${d['MONTANT_DETAIL'].sum() / 1e6:,.1f}M", flush=True)
        tmp.unlink()
    t = pd.concat(parts, ignore_index=True)
    t.to_parquet(out, index=False)
    kinds = t.groupby("DESCR_LONGUE")["MONTANT_DETAIL"].sum().sort_values(ascending=False) / 1e6
    print(f"{len(t):,} tax lines, {t['ID_CUM'].nunique():,} units, ${t['MONTANT_DETAIL'].sum() / 1e6:,.0f}M in {YEAR}")
    print(json.dumps(kinds.head(25).round(1).to_dict(), ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
