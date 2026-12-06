"""Copenhagen: Denmark's municipalities tax land. Each property's land tax (grundskyld) is 5.1 per thousand of 80% of
its land value; business properties also pay a levy (dækningsafgift, 12.7 per thousand of its base); public properties
pay a fixed levy instead. Each part is computed from the latest public valuations (Datafordeler's VUR) and scaled to its
total in the 2026 budget proposal. Costs: the 2025 accounts by function (Statistics Denmark, REGK31), gross current
spending, schools, childcare, self-funded utilities and cash transfers left out. Outlines from the cadastre (MAT),
homes and floor area from the building register (BBR), streets from OpenStreetMap. Data: copenhagen_fetch.py.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.copenhagen
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from ..common import RAW, WEB, grid, groups_table, spread, write_grid, write_json

D = RAW / "copenhagen"
CRS = 25832
TOTALS = {"land_tax": 3_799.4e6, "business_levy": 1_186.8e6, "public_levy": 291.7e6}  # DKK, the 2026 budget proposal
# functions (main.sub) to the study's rules; everything else under 0, 2, 4, 5 and 6 goes over taxed buildings
STREETS = ("2.", "0.52")
EVERY = ("0.28", "0.32", "0.35", "3.32", "3.35", "3.38")
LEFT_OUT = ("1.", "3.22", "3.30", "3.44", "3.45", "3.46", "5.25", "5.46", "5.48", "5.50", "5.52", "5.54", "5.57", "5.58",
            "5.60", "5.61", "5.62", "5.63", "5.64", "5.65", "5.66", "5.77", "5.80", "5.81", "5.82", "7.", "8.")


def budget() -> tuple[dict, dict]:
    """2025 gross current spending by function, in DKK, to the three rules; the functions left out are listed apart."""
    d = pd.read_csv(D / "regk31_101_2025.csv", sep=";")
    d = d[d["DRANST"].str.startswith("1") & d["ART"].eq("Gross Expenditure")].copy()
    d["v"] = pd.to_numeric(d["INDHOLD"].astype(str).str.replace("..", "", regex=False), errors="coerce").fillna(0) * 1000
    d["code"] = d["FUNKTION"].str.extract(r"^(\d\.\d\d)")[0]
    by = d.groupby("code")["v"].sum()
    rules, out = {"streets": 0.0, "every_lot": 0.0, "taxed_lot": 0.0}, {}
    for code, v in by.items():
        if code.startswith(LEFT_OUT):
            out[code] = float(v)
        elif code.startswith(STREETS):
            rules["streets"] += v
        elif code.startswith(EVERY):
            rules["every_lot"] += v
        else:
            rules["taxed_lot"] += v
    return rules, out


LABELS = {"houses": "Mostly houses", "flats": "Mostly apartment buildings and condominiums", "commercial": "Mostly shops, offices and other businesses",
          "industrial": "Mostly factories and warehouses", "public": "Public land: schools, hospitals, parks and other public property",
          "vacant": "Undeveloped land", "other": "Other land"}
CLASS = {"houses": "houses", "flats": "multi", "commercial": "commercial", "industrial": "industrial", "public": "public", "vacant": "other", "other": "other"}
BENYTTELSE = {"01": "houses", "08": "houses", "02": "commercial", "03": "commercial", "04": "industrial", "05": "other", "06": "other", "07": "other", "09": "vacant"}


def kind_from_bbr(code: float) -> str | None:
    """The building register's main use (byg021) to a group, for properties whose valuation has no use code."""
    if not code or np.isnan(code):
        return None
    c = int(code)
    return ("houses" if c in (110, 120, 121, 122, 130, 131, 132) else "flats" if 140 <= c < 200 else "industrial" if 200 <= c < 300
            else "commercial" if 300 <= c < 400 else "public" if 400 <= c < 500 else "other")


def latest_valuations() -> pd.DataFrame:
    x = pd.read_csv(D / "vur_xref.csv", dtype={"BFEnummer": str})
    v = pd.read_csv(D / "valuations.csv", dtype={"benyttelseKode": str, "daekningsafgiftPligtKode": str, "daekningsafgiftPligtTypeKode": str})
    m = x.merge(v, left_on="fkEjendomsvurderingID", right_on="id", how="inner")
    return m.sort_values(["aar", "id"]).drop_duplicates("BFEnummer", keep="last").set_index("BFEnummer")


def build() -> None:
    parcels = pd.read_csv(D / "parcels.csv", dtype=str)
    out = gpd.read_file(D / "properties.gpkg").dissolve(by="bfe", as_index=False)  # a property's records drawn once
    out["geometry"] = shapely.make_valid(out.geometry.values)
    val = latest_valuations()
    condos = pd.read_csv(D / "condos.csv", dtype=str) if (D / "condos.csv").exists() else pd.DataFrame(columns=["BFEnummer", "samletFastEjendomLokalId"])
    num = lambda s: pd.to_numeric(s, errors="coerce").fillna(0)  # noqa: E731
    # condominium units carry their own land values: a property with valued units takes their sum, not its own as well
    u = condos.join(val, on="BFEnummer", how="left")
    u["g"], u["f"] = num(u["grundvaerdiBeloeb"]), num(u["daekningsafgiftForskelVaerdi"])
    units = u.groupby("samletFastEjendomLokalId").agg(g=("g", "sum"), f=("f", "sum"), n=("BFEnummer", "size"), valued=("g", lambda s: (s > 0).sum()))
    own = val.reindex(out["bfe"].astype(str))
    out["g_own"], out["f_own"] = num(own["grundvaerdiBeloeb"]).values, num(own["daekningsafgiftForskelVaerdi"]).values
    uu = units.reindex(out["bfe"].astype(str))
    out["g_units"], out["n_units"] = num(uu["g"]).values, num(uu["n"]).values
    both = ((out["g_own"] > 0) & (out["g_units"] > 0)).sum()
    out["g"] = np.where(out["g_units"] > 0, out["g_units"], out["g_own"])
    out["f"] = np.where(num(uu["f"]).values > 0, num(uu["f"]).values, out["f_own"])
    print(f"Copenhagen: {len(out):,} properties ({int((out['n_units'] > 0).sum()):,} divided into {int(out['n_units'].sum()):,} condominium units; "
          f"{both:,} with land values on both the parent and its units: the units' are used); land values DKK {out['g'].sum() / 1e9:,.1f}bn", flush=True)
    for c in ("juridiskKategoriTekst", "daekningsafgiftPligtKode", "daekningsafgiftPligtTypeKode", "benyttelseKode"):
        print(f"  {c}: {own[c].value_counts().head(8).to_dict()}", flush=True)
    raise SystemExit("stop here: read the categories above, then set the public and business rules")


if __name__ == "__main__":
    build()
    r, o = budget()
    print({k: f"DKK {v / 1e6:,.0f}M" for k, v in r.items()}, f"| left out DKK {sum(o.values()) / 1e6:,.0f}M:",
          {k: round(v / 1e6) for k, v in sorted(o.items(), key=lambda kv: -kv[1])[:8]})
