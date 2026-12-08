"""El Paso: the City of El Paso's 2026 certified roll from El Paso Central Appraisal District's export (the PACS appraisal
export, layout 8.0.34: the same positions as Travis's 8.0.33 for every field read here, checked against the data).

EPCAD's Open Government page publishes the files; its download server refuses scripts, so they come through a browser
into data/raw/el-paso/ (2026_Certified_Export_Files.zip, 2026_Codes.zip, layout_8.0.34.zip). This streams the entity
file (APPRAISAL_ENTITY_INFO, 8.8 GB) for the City's rows (entity CEP) and the property file (APPRAISAL_INFO, 4.4 GB) for
those properties, into city_entity.parquet and city_property.parquet.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.el_paso_fetch
"""
from __future__ import annotations

import zipfile

import pandas as pd

from ..common import RAW
from .austin_fetch import ENT, PROP, VALS, cut

D = RAW / "el-paso"
ZIPF = D / "2026_Certified_Export_Files.zip"
CITY = "CEP"


def member(z: zipfile.ZipFile, part: str) -> str:
    return next(n for n in z.namelist() if n.endswith(part))


def main() -> None:
    with zipfile.ZipFile(ZIPF) as z:
        rows = []
        with z.open(member(z, "_APPRAISAL_ENTITY_INFO.TXT")) as fh:
            for raw in fh:
                t = raw.decode("latin-1")
                if t[53:63].strip() == CITY:
                    rows.append(cut(t, ENT))
        ent = pd.DataFrame(rows)
        ent["prop_id"] = ent["prop_id"].str.strip().str.lstrip("0")
        ent.to_parquet(D / "city_entity.parquet")
        ids = set(ent["prop_id"])
        print(f"  entity {CITY}: {len(ent):,} rows, {len(ids):,} properties", flush=True)
        props = []
        with z.open(member(z, "_APPRAISAL_INFO.TXT")) as fh:
            for raw in fh:
                t = raw.decode("latin-1")
                if t[0:12].strip().lstrip("0") in ids:
                    props.append(cut(t, {**PROP, **VALS}))
        pr = pd.DataFrame(props)
        pr["prop_id"] = pr["prop_id"].str.strip().str.lstrip("0")
        pr.to_parquet(D / "city_property.parquet")
        print(f"  properties: {len(pr):,}", flush=True)


DET = {"prop_id": (1, 12), "imprv_id": (17, 28), "det_type": (41, 50), "det_desc": (51, 75), "det_class": (76, 85), "area": (94, 108)}
INFO = {"prop_id": (1, 12), "imprv_id": (17, 28), "imprv_type_cd": (29, 38), "imprv_type_desc": (39, 63), "imprv_state_cd": (64, 68)}


def details() -> None:
    """The City's properties' buildings (APPRAISAL_IMPROVEMENT_INFO: type and state code) and their parts (APPRAISAL_
    IMPROVEMENT_DETAIL: type, description, class and area; the layout sheet leaves positions 41-85 unlabelled, read here
    from the data: type 41-50, description 51-75, class 76-85), for homes and floor space by use."""
    ids = set(pd.read_parquet(D / "city_entity.parquet")["prop_id"])
    with zipfile.ZipFile(ZIPF) as z:
        for part, spec, out in (("_APPRAISAL_IMPROVEMENT_INFO.TXT", INFO, "city_improvements.parquet"), ("_APPRAISAL_IMPROVEMENT_DETAIL.TXT", DET, "city_details.parquet")):
            rows = []
            with z.open(member(z, part)) as fh:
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
    details() if sys.argv[1:] == ["details"] else main()
