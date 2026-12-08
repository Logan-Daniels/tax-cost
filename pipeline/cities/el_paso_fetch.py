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


if __name__ == "__main__":
    main()
