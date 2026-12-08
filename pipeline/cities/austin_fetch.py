"""Austin: Travis Central Appraisal District's parcels from Travis County's public map service (TCAD_public, 389,622
parcels, rebuilt monthly from TCAD's records), paged 2,000 at a time in NAD83 / UTM zone 14N and saved page by page.
The values come from TCAD's 2026 certified appraisal export (downloaded beside them). No owner fields are requested.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.austin_fetch
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request

import geopandas as gpd
import pandas as pd

from ..common import RAW

D = RAW / "austin"
Q = "https://gis.traviscountytx.gov/server1/rest/services/Boundaries_and_Jurisdictions/TCAD_public/MapServer/0/query"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"}


def main() -> None:
    (D / "pages").mkdir(parents=True, exist_ok=True)
    offset = 0
    while True:
        f = D / "pages" / f"p_{offset:07d}.parquet"
        if not f.exists():
            q = {"where": "1=1", "outFields": "PROP_ID,geo_id,entities,tcad_acres", "orderByFields": "OBJECTID", "outSR": 26914,
                 "resultOffset": offset, "resultRecordCount": 2000, "f": "geojson"}
            feats = None
            for attempt in range(8):
                try:
                    req = urllib.request.Request(Q + "?" + urllib.parse.urlencode(q), headers=UA)
                    with urllib.request.urlopen(req, timeout=300) as r:
                        feats = json.loads(r.read()).get("features", [])
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"  {offset}: {e}; retrying", flush=True)
                    time.sleep(15 * (attempt + 1))
            if feats is None:
                raise RuntimeError(f"offset {offset} failed")
            if not feats:
                break
            gpd.GeoDataFrame.from_features(feats, crs=26914).to_parquet(f)
            if offset % 40_000 == 0:
                print(f"  {offset + len(feats):,} parcels", flush=True)
        offset += 2000
    parts = [gpd.read_parquet(p) for p in sorted((D / "pages").glob("p_*.parquet"))]
    gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=26914).to_parquet(D / "parcels.parquet")
    print("parcels saved", flush=True)


ENT = {"prop_id": (1, 12), "sup_num": (18, 29), "owner_id": (30, 41), "entity_cd": (54, 63), "assessed_val": (149, 163), "taxable_val": (164, 178),
       "hs_amt": (299, 313), "ov65_amt": (314, 328), "dp_amt": (329, 343), "dv_amt": (344, 358), "ex_amt": (359, 373), "market_value": (389, 403),
       "appraised_value": (404, 418), "hs_cap": (419, 433), "freeze_yr": (615, 618), "freeze_ceiling": (619, 633)}
PROP = {"prop_id": (1, 12), "prop_type_cd": (13, 17), "sup_num": (23, 34), "geo_id": (547, 596), "appraised_val": (1916, 1930), "assessed_val": (1946, 1960),
        "hs_exempt": (2609, 2609), "imprv_state_cd": (2732, 2741), "land_state_cd": (2742, 2751), "market_value": (4214, 4227), "situs_unit": (4475, 4479)}


def cut(line: str, spec: dict) -> dict:
    return {k: line[a - 1:b].strip() for k, (a, b) in spec.items()}


def roll(entity: str = "02") -> None:
    """The City of Austin's rows (entity 02) of TCAD's 2026 certified export, streamed from the zip (PROP_ENT.TXT is 9.8 GB),
    and the property file's rows for the same properties: one parquet each."""
    import zipfile
    rows, ids = [], set()
    with zipfile.ZipFile(D / "tcad_2026_certified.zip") as z:
        with z.open("PROP_ENT.TXT") as f:
            for raw in f:
                s = raw.decode("latin-1")
                if s[53:63].strip() == entity:
                    r = cut(s, ENT)
                    rows.append(r)
                    ids.add(r["prop_id"])
        ent = pd.DataFrame(rows)
        ent.to_parquet(D / "city_entity.parquet")
        print(f"  entity {entity}: {len(ent):,} rows, {len(ids):,} properties", flush=True)
        rows = []
        with z.open("PROP.TXT") as f:
            for raw in f:
                s = raw.decode("latin-1")
                if s[0:12].strip() in ids:
                    rows.append(cut(s, PROP))
        pd.DataFrame(rows).to_parquet(D / "city_property.parquet")
        print(f"  property rows: {len(rows):,}", flush=True)


def situs() -> None:
    """Addresses: every parcel's (no geometry) and the roll's for the City's properties, so the properties with no parcel
    of their own (condominium regimes TCAD's public layer leaves unattributed) can be placed by address."""
    import zipfile
    rows, offset = [], 0
    while True:
        q = {"where": "1=1", "outFields": "PROP_ID,situs_num,situs_street,situs_street_prefx,situs_street_suffix,situs_zip", "orderByFields": "OBJECTID",
             "returnGeometry": "false", "resultOffset": offset, "resultRecordCount": 2000, "f": "json"}
        req = urllib.request.Request(Q + "?" + urllib.parse.urlencode(q), headers=UA)
        with urllib.request.urlopen(req, timeout=300) as r:
            feats = json.loads(r.read()).get("features", [])
        if not feats:
            break
        rows += [x["attributes"] for x in feats]
        offset += 2000
    pd.DataFrame(rows).to_parquet(D / "parcel_situs.parquet")
    ids = set(pd.read_parquet(D / "city_entity.parquet")["prop_id"].str.strip().str.lstrip("0"))
    out = []
    with zipfile.ZipFile(D / "tcad_2026_certified.zip") as z, z.open("PROP.TXT") as fh:
        for raw in fh:
            t = raw.decode("latin-1")
            pid = t[0:12].strip().lstrip("0")
            if pid in ids:
                out.append({"prop_id": pid, "street": t[1049:1099].strip(), "zip": t[1139:1149].strip(), "num": t[4459:4474].strip(), "unit": t[4474:4479].strip()})
    pd.DataFrame(out).drop_duplicates("prop_id").to_parquet(D / "roll_situs.parquet")
    print(f"  addresses: {len(rows):,} parcels, {len(out):,} roll properties", flush=True)


VALS = {"prop_id": (1, 12), "land_hstd_val": (1796, 1810), "land_non_hstd_val": (1811, 1825), "imprv_hstd_val": (1826, 1840),
        "imprv_non_hstd_val": (1841, 1855), "ag_use_val": (1856, 1870), "ag_market": (1871, 1885), "timber_market": (1901, 1915)}


def values() -> None:
    """Land and improvement values, and agricultural valuation, for the City's properties (PROP.TXT), so the builder can
    tell vacant commercial land and land valued for farming from built commercial land."""
    import zipfile
    ids = set(pd.read_parquet(D / "city_entity.parquet")["prop_id"].str.strip().str.lstrip("0"))
    rows = []
    with zipfile.ZipFile(D / "tcad_2026_certified.zip") as z, z.open("PROP.TXT") as fh:
        for raw in fh:
            t = raw.decode("latin-1")
            pid = t[0:12].strip().lstrip("0")
            if pid in ids:
                r = cut(t, VALS)
                r["prop_id"] = pid
                rows.append(r)
    pd.DataFrame(rows).drop_duplicates("prop_id").to_parquet(D / "city_values.parquet")
    print(f"  values: {len(rows):,} properties", flush=True)


def improvements() -> None:
    """The City's properties' buildings (IMP_INFO: type and its description, e.g. OFFICE (SMALL), STRIP CTR, HIRISE CONDO/APT)
    and their parts (IMP_DET: type, description and area), for floor space by use; positions as El Paso's 8.0.34 export,
    the same as these files' in 8.0.33."""
    import zipfile
    from .el_paso_fetch import DET, INFO
    ids = set(pd.read_parquet(D / "city_entity.parquet")["prop_id"].astype(str).str.strip().str.lstrip("0"))
    with zipfile.ZipFile(D / "tcad_2026_certified.zip") as z:
        for name, spec, out in (("IMP_INFO.TXT", INFO, "city_improvements.parquet"), ("IMP_DET.TXT", DET, "city_details.parquet")):
            rows = []
            with z.open(name) as fh:
                for raw in fh:
                    t = raw.decode("latin-1")
                    if t[0:12].strip().lstrip("0") in ids:
                        rows.append(cut(t, spec))
            d = pd.DataFrame(rows)
            d["prop_id"] = d["prop_id"].str.strip().str.lstrip("0")
            if "area" in d:
                d["area"] = pd.to_numeric(d["area"], errors="coerce").fillna(0.0)
            d.to_parquet(D / out)
            print(f"  {out}: {len(d):,} rows", flush=True)


if __name__ == "__main__":
    import sys
    {"roll": roll, "situs": situs, "values": values, "improvements": improvements}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
