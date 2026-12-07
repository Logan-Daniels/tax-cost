"""Tallinn: Estonia taxes land alone. Each cadastral unit's 2026 taxable land value (Maa- ja Ruumiamet's cadastre,
maks_hind) times its rate by intended use (0.5% for residential and profit-yielding land, 1% for other land: the city's
2026 rates), less the homeowner exemption of up to EUR 1,000 per home (a house's residential tax up to EUR 1,000; an
apartment building's land, shared among its homes, falls within it), with state and municipal land exempt; scaled to
the land tax in the city's 2026 budget (EUR 36.4M), which also carries the 10% cap on each bill's annual increase.
Costs: the city's 2025 operating budget by area (the budget annex in Riigi Teataja; education left out), streets
from OpenStreetMap, houses and apartment buildings told apart by OpenStreetMap's building types. Homes aren't counted
yet (the building register's open data isn't reachable from here), so Tallinn has no density measures.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.tallinn
"""
from __future__ import annotations

import collections
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json

D = RAW / "tallinn"
CRS = 3301
LAND_TAX_2026 = 36.4e6  # the 2026 budget's land tax revenue (ERR, 5 February 2026)
INTEREST_2026 = 11.0e6  # the 2026 budget's interest costs, with the other debt-linked spending over all land
RATE_RES, RATE_FARM, RATE_OTHER = 0.005, 0.005, 0.01
HOME_EXEMPTION = 1000.0
PUBLIC = {"Munitsipaalomand", "Riigiomand"}
FLATS = {"apartments", "residential", "dormitory"}
HOUSES = {"house", "detached", "semidetached_house", "terrace", "bungalow", "farm"}
AREAS = {"liikuvus": "streets", "tehnovõrgud": "streets", "keskkonnahoid": "streets",
         "kultuur": "every_lot", "sport ja liikumisharrastus": "every_lot", "linnamaastik": "every_lot",
         "sotsiaalhoolekanne": "taxed_lot", "linnavara": "taxed_lot", "tervis ja tervishoid": "taxed_lot",
         "juhtimine ja tugiteenused": "taxed_lot", "ettevõtluskeskkond": "taxed_lot", "linnaplaneerimine": "taxed_lot",
         "korrakaitse": "taxed_lot", "haridus ja noorsootöö": None}
LABELS = {"other": "Transport, utilities and other", "houses": "Mostly houses", "flats": "Mostly apartment buildings", "commercial": "Mostly shops, offices and other businesses",
          "industrial": "Mostly factories, warehouses and other production land", "farm": "Farmland and forest",
          "vacant": "Land with no intended use", "exempt": "Public land: streets, schools, hospitals and other public buildings",
          "parks": "Parks, squares and water"}
CLASS = {"other": "other", "houses": "houses", "flats": "multi", "commercial": "commercial", "industrial": "industrial", "farm": "other",
         "vacant": "other", "exempt": "public", "parks": "public"}


def budget() -> tuple[dict, dict]:
    """The 2025 operating budget summed by area from the budget annex's 'Valdkond:' lines (asterisks and (ü) marks folded)."""
    t = (D / "budget_2025_expenses.txt").read_text()
    by = collections.Counter()
    for m in re.finditer(r"Valdkond:\s*([^\d\n]+?)\s+(-?\d[\d ]*\d|\d)\s*$", t, flags=re.M):
        key = re.sub(r"\s*\(ü\)|\*", "", m.group(1)).strip().lower()
        by[key] += int(m.group(2).replace(" ", ""))
    out = {"streets": 0.0, "every_lot": INTEREST_2026, "taxed_lot": 0.0}
    for k, v in by.items():
        rule = AREAS.get(k, "taxed_lot")
        if rule:
            out[rule] += v
    return out, dict(by)


def build() -> None:
    p = gpd.read_file(D / "Tallinn_KATASTER_GPKG.gpkg").to_crs(CRS)
    p = p[p.geometry.notna() & ~p.geometry.is_empty].reset_index(drop=True)
    p["geometry"] = shapely.make_valid(p.geometry.values)
    value = pd.to_numeric(p["maks_hind"], errors="coerce").fillna(0)
    shares = {k: pd.to_numeric(p[f"so_prts{k}"], errors="coerce").fillna(0) / 100 for k in (1, 2, 3)}
    uses = {k: p[f"siht{k}"].fillna("").astype(str) for k in (1, 2, 3)}
    res = sum(shares[k] * (uses[k] == "ELAMUMAA") for k in (1, 2, 3))
    farm = sum(shares[k] * (uses[k] == "MAATULUNDUSMAA") for k in (1, 2, 3))
    other = (1 - res - farm).clip(lower=0)
    public = p["omvorm"].isin(PUBLIC)
    box = gpd.GeoSeries([shapely.box(*p.to_crs(4326).total_bounds)], crs=4326)
    b = gpd.read_file(f"zip://{D / 'estonia-osm.shp.zip'}!gis_osm_buildings_a_free_1.shp", columns=["type"], mask=box).to_crs(CRS)
    b["area"] = b.geometry.area
    b["kind"] = np.where(b["type"].isin(FLATS), "flats", np.where(b["type"].isin(HOUSES), "houses", "other"))
    j = gpd.sjoin(gpd.GeoDataFrame(b[["kind", "area"]], geometry=b.geometry.centroid, crs=CRS), p[["geometry"]], predicate="within")
    fp = j.groupby(["index_right", "kind"])["area"].sum().unstack(fill_value=0).reindex(p.index, fill_value=0)
    for c in ("flats", "houses", "other"):
        if c not in fp:
            fp[c] = 0.0
    built = fp.sum(axis=1) > 0
    s1 = uses[1]
    group = np.select(
        [public & s1.isin(["ULDKASUTATAV_MAA", "VEEKOGUDE_MAA"]), public, s1 == "ELAMUMAA",
         s1 == "ARIMAA", s1.isin(["TOOTMISMAA", "MAETOOSTUSMAA"]), s1 == "MAATULUNDUSMAA", s1 == "SIHTOTSTARBETA_MAA",
         s1.isin(["ULDKASUTATAV_MAA", "VEEKOGUDE_MAA"])],
        ["parks", "exempt", np.where(fp["flats"] > fp["houses"], "flats", "houses"),
         "commercial", "industrial", "farm", "vacant", "parks"], default="commercial")
    p["group"] = group
    p["desc"] = s1.map({"TRANSPORDIMAA": "transport", "JAATMEHOIDLA_MAA": "utility waste", "RIIGIKAITSEMAA": "military government", "SOTSIAALMAA": "institution",
                        "ULDKASUTATAV_MAA": "park", "MAETOOSTUSMAA": "mining heavy industry", "KAITSEALUNE_MAA": "park nature"}).fillna("")
    res_tax = value * RATE_RES * res
    tax = res_tax + value * (RATE_FARM * farm + RATE_OTHER * other)
    tax = tax - np.where(p["group"] == "houses", np.minimum(res_tax, HOME_EXEMPTION), np.where(p["group"] == "flats", res_tax, 0.0))
    tax = tax.where(~public, 0.0).clip(lower=0)
    k_tax = LAND_TAX_2026 / tax.sum()
    p["tax"] = tax * k_tax
    p["value"] = value
    p["land"] = value
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & built
    print(f"Tallinn: {len(p):,} cadastral units, taxable land value EUR {value.sum() / 1e9:,.2f}bn; computed tax EUR {tax.sum() / 1e6:,.1f}M "
          f"scaled to the budget's EUR {LAND_TAX_2026 / 1e6:,.1f}M (x{k_tax:.2f}); {int(public.sum()):,} public units exempt; "
          f"OSM buildings {len(b):,} ({built.mean() * 100:.0f}% of units built on)", flush=True)
    money, areas = budget()
    shape = shapely.union_all(shapely.make_valid(p.geometry.values)).buffer(50)
    roads = gpd.read_file(f"zip://{D / 'estonia-osm.shp.zip'}!gis_osm_roads_free_1.shp", columns=["fclass"], mask=box).to_crs(CRS)
    roads = roads[roads["fclass"].isin(["primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "service"])]
    streets = gpd.clip(roads, shape).geometry
    cost, info = spread(p, streets, money)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=False)  # subgroups; transport and utilities to other
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": "tallinn", "name": "Tallinn", "country": "Estonia", "centre": [59.4370, 24.7536], "year": 2026, "currency": "EUR", "heights": False, "tax_word": "land tax"}
    write_grid(g, CRS, WEB / "tallinn" / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    total = sum(money.values())
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": {**info, "by_area_2025": areas, "rules": money, "total": float(total)},
               "cost_to_tax": float(k), "left_out": float(areas.get("haridus ja noorsootöö", 0)), "lot_ha": float(p.geometry.area.sum() / 1e4),
               "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()), "cells_deficit": int((g.net < 0).sum()),
               "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups,
               "land_tax": {"computed": float(tax.sum()), "budget_2026": LAND_TAX_2026, "rates": {"residential": RATE_RES, "profit_yielding": RATE_FARM, "other": RATE_OTHER},
                            "home_exemption": HOME_EXEMPTION}}
    write_json(WEB / "tallinn" / "summary.json", summary, pretty=True)
    print(f"Tallinn: spending EUR {total / 1e6:,.1f}M spread ({info.get('placed_pct', 0):.0f}% of street points placed), costs scaled x{k:.3f}; "
          f"{len(g):,} squares, {summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax EUR {r['tax_ha']:,.0f}/ha, cost EUR {r['cost_ha']:,.0f}/ha on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
