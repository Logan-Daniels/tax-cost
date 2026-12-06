"""Copenhagen's properties from Datafordeler (Logan's API key, DATAFORDELER_API_KEY in ~/.config/road-danger/keys.env):
the parcels (MAT_Jordstykke) with their properties' numbers (BFE), the properties' outlines (MAT_SamletFastEjendom),
their latest public valuations (VUR) and the dwellings in the building register (BBR). The registers refuse
introspection, so field names come from the published schemas (datafordeler.dk/GraphQLSchema/<register>.graphql).

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.copenhagen_fetch parcels outlines
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely

from ..common import RAW

D = RAW / "copenhagen"
KOMMUNE = "0101"
WHEN = "2026-12-06T00:00:00Z"
BT = f'registreringstid: "{WHEN}", virkningstid: "{WHEN}"'  # MAT's bitemporal registers need a moment to read at


def key() -> str:
    for line in (Path.home() / ".config/road-danger/keys.env").read_text().splitlines():
        if line.startswith("DATAFORDELER_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("no DATAFORDELER_API_KEY in keys.env")


def gql(service: str, query: str, tries: int = 5) -> dict:
    url = f"https://graphql.datafordeler.dk/{service}/v2?apikey={key()}"
    body = json.dumps({"query": query}).encode()
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    d = json.loads(r.read())
            except urllib.error.HTTPError as e:  # a 400 carries the register's own message in its body
                raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:400]}") from None
            if d.get("errors"):
                raise RuntimeError(d["errors"][0]["message"][:400])
            return d["data"]
        except Exception as e:  # noqa: BLE001
            if i == tries - 1 or "must be specified" in str(e) or "does not exist" in str(e):
                raise
            time.sleep(5 * (i + 1))
    return {}


def pages(service: str, entity: str, args: str, fields: str, size: int = 1000) -> list[dict]:
    out, after = [], None
    while True:
        a = f"first: {size}" + (f", after: {json.dumps(after)}" if after else "") + (f", {args}" if args else "")
        d = gql(service, f"{{ {entity}({a}) {{ nodes {{ {fields} }} pageInfo {{ hasNextPage endCursor }} }} }}")[entity]
        out += d["nodes"]
        if not d["pageInfo"]["hasNextPage"]:
            return out
        after = d["pageInfo"]["endCursor"]
        time.sleep(0.3)


def parcels() -> None:
    rows = pages("MAT", "MAT_Jordstykke", f'{BT}, where: {{kommuneLokalId: {{eq: "{KOMMUNE}"}}}}',
                 "id_lokalId matrikelnummer ejerlavLokalId registreretAreal vejareal samletFastEjendomLokalId")
    df = pd.DataFrame(rows)
    df.to_csv(D / "parcels.csv", index=False)
    print(f"{len(df):,} parcels, {df['samletFastEjendomLokalId'].nunique():,} properties, {df['registreretAreal'].sum() / 1e4:,.0f} ha registered", flush=True)


def outlines(batch: int = 100) -> None:
    bfe = sorted(pd.read_csv(D / "parcels.csv", dtype=str)["samletFastEjendomLokalId"].dropna().unique())
    rows = []
    for i in range(0, len(bfe), batch):
        ids = json.dumps(bfe[i:i + batch])
        rows += pages("MAT", "MAT_SamletFastEjendom", f"{BT}, where: {{id_lokalId: {{in: {ids}}}}}", "id_lokalId geometri { wkt }", size=batch)
        if i // batch % 20 == 0:
            print(f"  outlines {min(i + batch, len(bfe)):,} of {len(bfe):,}", flush=True)
        time.sleep(0.3)
    g = gpd.GeoDataFrame({"bfe": [r["id_lokalId"] for r in rows]},
                         geometry=shapely.from_wkt([(r.get("geometri") or {}).get("wkt") for r in rows]), crs=25832)
    g.to_file(D / "properties.gpkg", driver="GPKG")
    print(f"{len(g):,} property outlines, {g.geometry.area.sum() / 1e4:,.0f} ha", flush=True)


def condos(batch: int = 100) -> None:
    """Condominium units (ejerlejligheder): each is a property of its own, valued on its own, on its parent property's land."""
    sfe = sorted(pd.read_csv(D / "parcels.csv", dtype=str)["samletFastEjendomLokalId"].dropna().unique())
    rows = []
    for i in range(0, len(sfe), batch):
        rows += pages("MAT", "MAT_Ejerlejlighed", f"{BT}, where: {{samletFastEjendomLokalId: {{in: {json.dumps(sfe[i:i + batch])}}}}}",
                      "BFEnummer samletFastEjendomLokalId ejerlejlighedsnummer fordelingstalTaeller fordelingstalNaevner samletAreal", size=1000)
        if i // batch % 50 == 0:
            print(f"  condominium parents {min(i + batch, len(sfe)):,} of {len(sfe):,}: {len(rows):,} units so far", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(D / "condos.csv", index=False)
    print(f"{len(df):,} condominium units under {df['samletFastEjendomLokalId'].nunique() if len(df) else 0:,} properties", flush=True)


VUR_FIELDS = ("id aar grundvaerdiBeloeb ejendomvaerdiBeloeb vurderetAreal benyttelseKode daekningsafgiftForskelVaerdi "
              "daekningsafgiftPligtKode daekningsafgiftPligtTypeKode juridiskKategoriKode juridiskKategoriTekst fkModerejendomID antalMedvurderedeLejligheder")


def valuations(batch: int = 100) -> None:
    """Every property's valuations, the parents' and the condominium units': BFE -> valuation ids (VUR_BFEKrydsreference),
    then the valuations (all years: the build takes each property's latest)."""
    bfe = set(pd.read_csv(D / "parcels.csv", dtype=str)["samletFastEjendomLokalId"].dropna())
    if (D / "condos.csv").exists():
        bfe |= set(pd.read_csv(D / "condos.csv", dtype=str)["BFEnummer"].dropna())
    bfe = sorted(int(b) for b in bfe)
    xref = []
    for i in range(0, len(bfe), batch):
        xref += pages("VUR", "VUR_BFEKrydsreference", f"where: {{BFEnummer: {{in: {json.dumps(bfe[i:i + batch])}}}}}",
                      "BFEnummer fkEjendomsvurderingID", size=1000)
        if i // batch % 100 == 0:
            print(f"  cross-references {min(i + batch, len(bfe)):,} of {len(bfe):,}: {len(xref):,}", flush=True)
    x = pd.DataFrame(xref)
    x.to_csv(D / "vur_xref.csv", index=False)
    ids = sorted(set(int(v) for v in x["fkEjendomsvurderingID"].dropna()))
    vals = []
    for i in range(0, len(ids), batch):
        vals += pages("VUR", "VUR_Ejendomsvurdering", f"where: {{id: {{in: {json.dumps(ids[i:i + batch])}}}}}", VUR_FIELDS, size=1000)
        if i // batch % 100 == 0:
            print(f"  valuations {min(i + batch, len(ids)):,} of {len(ids):,}", flush=True)
    v = pd.DataFrame(vals)
    v.to_csv(D / "valuations.csv", index=False)
    print(f"{len(x):,} cross-references for {x['BFEnummer'].nunique():,} properties; {len(v):,} valuations, years {sorted(v['aar'].dropna().unique().tolist())[-4:]}", flush=True)


def homes() -> None:
    """The building register's buildings in Copenhagen: dwellings with and without kitchens, floor areas, storeys,
    the parcel each stands on and its point."""
    rows = pages("BBR", "BBR_Bygning", f'{BT}, where: {{kommunekode: {{eq: "{KOMMUNE}"}}}}',
                 "id_lokalId status byg021BygningensAnvendelse byg024AntalLejlighederMedKoekken byg025AntalLejlighederUdenKoekken "
                 "byg038SamletBygningsareal byg039BygningensSamledeBoligAreal byg040BygningensSamledeErhvervsAreal byg041BebyggetAreal "
                 "byg054AntalEtager jordstykke byg404Koordinat { wkt }")
    g = gpd.GeoDataFrame(pd.DataFrame(rows).drop(columns=["byg404Koordinat"]),
                         geometry=shapely.from_wkt([(r.get("byg404Koordinat") or {}).get("wkt") for r in rows]), crs=25832)
    g.to_file(D / "buildings.gpkg", driver="GPKG")
    n = pd.to_numeric(g["byg024AntalLejlighederMedKoekken"], errors="coerce").fillna(0) + pd.to_numeric(g["byg025AntalLejlighederUdenKoekken"], errors="coerce").fillna(0)
    print(f"{len(g):,} buildings, {n.sum():,.0f} dwellings, statuses {g['status'].value_counts().head(4).to_dict()}", flush=True)


def units() -> None:
    """The building register's units in Copenhagen (BBR_Enhed): homes are the units whose use (enh020) is residential;
    the building counts (byg024, byg025) come back empty from this register version, so homes are counted here."""
    rows = pages("BBR", "BBR_Enhed", f'{BT}, where: {{kommunekode: {{eq: "{KOMMUNE}"}}}}',
                 "id_lokalId status bygning enh020EnhedensAnvendelse enh026EnhedensSamledeAreal enh027ArealTilBeboelse enh028ArealTilErhverv")
    df = pd.DataFrame(rows)
    df.to_csv(D / "units.csv", index=False)
    use = pd.to_numeric(df["enh020EnhedensAnvendelse"], errors="coerce")
    print(f"{len(df):,} units; residential (use 110-190) {int(use.between(110, 199).sum()):,}; statuses {df['status'].value_counts().head(5).to_dict()}", flush=True)


def latest(batch: int = 100, keep: int = 2) -> None:
    """The latest valuations only: each property's history runs to dozens of valuations (2.2 million for Copenhagen's
    149,000 properties), so take each property's `keep` highest valuation ids (ids grow with time) and let the build
    pick the latest year among them."""
    x = pd.read_csv(D / "vur_xref.csv")
    ids = sorted(set(int(v) for v in x.sort_values("fkEjendomsvurderingID").groupby("BFEnummer").tail(keep)["fkEjendomsvurderingID"]))
    vals = []
    for i in range(0, len(ids), batch):
        vals += pages("VUR", "VUR_Ejendomsvurdering", f"where: {{id: {{in: {json.dumps(ids[i:i + batch])}}}}}", VUR_FIELDS, size=1000)
        if i // batch % 200 == 0:
            print(f"  valuations {min(i + batch, len(ids)):,} of {len(ids):,}", flush=True)
    v = pd.DataFrame(vals)
    v.to_csv(D / "valuations.csv", index=False)
    print(f"{len(v):,} valuations for {x['BFEnummer'].nunique():,} properties; years {v['aar'].value_counts().sort_index().tail(5).to_dict()}", flush=True)


if __name__ == "__main__":
    for step in sys.argv[1:] or ["parcels", "outlines"]:
        globals()[step]()
