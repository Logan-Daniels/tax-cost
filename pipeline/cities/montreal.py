"""Montréal: every unit's 2026 municipal taxes from the City's annual tax files (Imposition annuelle de taxes
municipales: every account's general, water, roads, transit and borough taxes, summed), on the units' outlines from
the assessment roll (Unités d'évaluation foncière), against the City's 2026 operating budget, spread as in
DECISIONS.md. The school tax is provincial in Quebec and not on these bills; water is paid from property taxes here,
so it stays in on both sides.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.montreal_fetch   # once, about 40 minutes
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.montreal
"""
from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pyogrio
import requests
import shapely

from ..common import TOWER_STOREYS, RAW, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "montreal", 32188  # NAD83 / MTM zone 8 (Quebec), metres
DIR = RAW / SLUG
UEF = "/vsizip/" + str(DIR / "uef.geojson.zip") + "/uniteevaluationfonciere.geojson"
STREETS_URL = "https://donnees.montreal.ca/dataset/geobase/resource/0bc4d2c2-2b8b-4d1f-a4a3-0f9e3a3a6c1e/download/geobase.json"
# 2026 budget (Budget de fonctionnement 2026, global summary), $ millions: $7,665.9 million in all. Urban planning,
# mobility and infrastructure (streets, water and sewers) along the streets; debt service, cash for capital and
# quality of life (large parks, sports and culture) over all lots; the rest, the boroughs' local services included,
# over taxed lots with buildings
TOTAL = 7_665.895
STREETS = 786.818
EVERY_LOT = 992.045 + 550.031 + 460.603
CLASS = {"houses": "houses", "plexes": "multi", "apartments": "multi", "condos": "multi", "commercial": "commercial",
         "industrial": "industrial", "vacant": "vacant", "exempt": "public", "other": "other"}
LABELS = {"houses": "Houses and duplexes (one or two dwellings)", "plexes": "Plexes (three to five dwellings)",
          "apartments": "Apartment buildings (six or more dwellings)", "condos": "Condominiums", "commercial": "Commercial and services",
          "industrial": "Industrial", "vacant": "Vacant land", "exempt": "Exempt (public, institutional, parks)", "other": "Transport, utilities and other"}


def group(code: str, units: float, condo: bool) -> str:
    c = str(code or "").strip()
    if condo and c.startswith("1"):
        return "condos"
    if c.startswith("1"):
        return "houses" if units <= 2 else "plexes" if units <= 5 else "apartments"
    if c[:1] in ("2", "3"):
        return "industrial"
    if c[:1] in ("5", "6"):
        return "commercial"
    if c[:1] == "9":
        return "vacant"
    return "other"


def lots() -> tuple[gpd.GeoDataFrame, dict]:
    u = pyogrio.read_dataframe(UEF, where="MUNICIPALITE = '50'")  # the City of Montréal, not the island's other cities
    u["id"] = pd.to_numeric(u["ID_UEV"], errors="coerce")
    t = pd.read_parquet(DIR / "taxes_2026.parquet")
    tax = t.groupby("ID_CUM")["MONTANT_DETAIL"].sum()
    u["tax"] = u["id"].map(tax).fillna(0.0)
    if "VAL_IMPOSABLE" in t:  # the general tax lines carry the taxable value, split between the rates' brackets
        general = t[t["DESCR_LONGUE"].astype(str).str.upper().str.replace("É", "E").str.startswith("TAXE GENERALE")]
        u["value_unit"] = u["id"].map(pd.to_numeric(general["VAL_IMPOSABLE"], errors="coerce").groupby(general["ID_CUM"]).sum()).fillna(0.0)
    else:
        u["value_unit"] = 0.0
    u["units"] = pd.to_numeric(u["NOMBRE_LOGEMENT"], errors="coerce").fillna(0)
    u["storeys"] = pd.to_numeric(u["ETAGE_HORS_SOL"], errors="coerce").fillna(0)
    u["floor"] = pd.to_numeric(u["SUPERFICIE_BATIMENT"], errors="coerce").fillna(0)  # floor area, m² (a condominium unit's own)
    u["built"] = u["floor"] > 0
    u["condo"] = u["CATEGORIE_UEF"].astype(str).str.startswith("Condo")
    # condominium units share their building's outline: one lot per outline, its units' taxes summed
    u["key"] = shapely.to_wkb(u.geometry.values, hex=True)
    by = u.groupby("key").agg(tax=("tax", "sum"), value=("value_unit", "sum"), units=("units", "sum"), floor=("floor", "sum"), built=("built", "any"), storeys=("storeys", "max"),
                              condo=("condo", "any"), code=("CODE_UTILISATION", "first"))
    first = u.drop_duplicates("key").set_index("key")
    p = gpd.GeoDataFrame(by, geometry=first.geometry.reindex(by.index).values, crs=4326).to_crs(CRS).reset_index(drop=True)
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    p["group"] = [group(c, n, k) for c, n, k in zip(p["code"], p["units"], p["condo"])]
    p.loc[p["tax"] <= 0, "group"] = "exempt"
    p["land"] = 0.0  # the tax files carry the taxable value, not land and building apart
    p["homes"] = p["units"]
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"] & (p["group"] != "vacant")
    matched = float(t[t["ID_CUM"].isin(set(u["id"].dropna()))]["MONTANT_DETAIL"].sum() / t["MONTANT_DETAIL"].sum() * 100)
    return p, {"units": int(len(u)), "lots": int(len(p)), "tax_file_total": float(t["MONTANT_DETAIL"].sum()), "matched_pct": matched}


def streets() -> gpd.GeoSeries:
    f = DIR / "geobase.geojson"
    if not f.exists():
        pkg = requests.get("https://donnees.montreal.ca/api/3/action/package_show?id=geobase", timeout=60,
                           headers={"User-Agent": "Mozilla/5.0 (Macintosh)"}).json()["result"]
        url = next(r["url"] for r in pkg["resources"] if r.get("format", "").lower() in ("geojson", "json"))
        r = requests.get(url, timeout=900, headers={"User-Agent": "Mozilla/5.0 (Macintosh)"})
        r.raise_for_status()
        f.write_bytes(r.content)
    s = gpd.read_file(f).to_crs(CRS)
    if "TYP_VOIE" in s.columns:  # leave out the autoroutes, which the Quebec government runs
        s = s[~s["TYP_VOIE"].astype(str).str.contains("Autoroute", case=False, na=False)]
    return s.geometry


def build() -> None:
    p, roll = lots()
    spend = {"streets": STREETS * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TOTAL - STREETS - EVERY_LOT) * 1e6}
    cost, info = spread(p, streets(), spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p.loc[p["cls"].eq("multi") & (p["storeys"] >= TOWER_STOREYS), "cls"] = "tower"  # the map's mid- and high-rise apartments
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Montréal", "country": "Canada", "centre": [45.5019, -73.5674], "year": 2026, "currency": "CAD", "heights": True}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "left_out_note": "nothing: water is paid from property taxes, and the school tax is provincial", "roll": roll,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Montréal: {roll['units']:,} assessment units in {len(p):,} lots; municipal taxes ${p['tax'].sum() / 1e6:,.0f}M "
          f"({roll['matched_pct']:.1f}% of the files' ${roll['tax_file_total'] / 1e6:,.0f}M matched); budget spread ${info['total'] / 1e6:,.0f}M "
          f"(streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
