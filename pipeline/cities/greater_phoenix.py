"""Greater Phoenix on one map: Maricopa County's cities and towns that levy a property tax, each with its own 2026 tax
(FY2027 primary and secondary rates from the County's adopted levies, on each parcel's assessed limited value, as for
Phoenix) and its own spending split (the Census of Governments' 2022 individual unit file: each city's current
operations by function), spread over its own lots and streets and scaled to its own tax, so each still adds up to zero;
the squares share one grid, each marked with the city covering most of its lot area.

Spending: highways (Census items E44, E45) along the streets; parks and recreation (E61) and interest on general debt
(I89) over every lot; police, fire, courts, administration, libraries, health, housing and the rest (E04, E05, E23,
E24, E25, E29, E31, E32, E50, E52, E59, E60, E62, E66, E77, E79, E89) over taxed lots with buildings; utilities,
airports, transit, hospitals and education left out. Only the split between the three matters, as each city's costs
are scaled to its own tax, so the 2022 split stands for 2026's. Phoenix's own page uses its adopted 2026-27 budget.

Towns that levy no property tax (Carefree, Cave Creek, Fountain Hills, Guadalupe, Litchfield Park, Paradise Valley,
Youngtown) and the unincorporated county are left out, as in the other regions; Peoria, Queen Creek and Wickenburg
are here for their Maricopa County parts. Lots: the County Assessor's parcels (maricopa_fetch; owner fields not
requested), each in the place whose limits hold it.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.maricopa_fetch      # once, the parcels
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.greater_phoenix
"""
from __future__ import annotations

import glob
import json

import geopandas as gpd
import numpy as np
import pandas as pd

from ..common import RAW, WEB, classify, grid, groups_table, spread, write_grid, write_json
from . import phoenix as PH

SLUG, CRS = "greater-phoenix", 32612
DIR = RAW / "maricopa"
RATES = {"0404720": ("Avondale", 0.5813 + 0.8779), "0407940": ("Buckeye", 1.5568 + 0.6932), "0412000": ("Chandler", 0.2059 + 0.8700),
         "0422220": ("El Mirage", 1.5470 + 0.8275), "0427050": ("Gila Bend", 0.7070), "0427400": ("Gilbert", 0.9800),
         "0427820": ("Glendale", 0.3096 + 1.0787), "0428380": ("Goodyear", 0.9082 + 0.8268), "0446000": ("Mesa", 0.8500),
         "0454050": ("Peoria", 0.2900 + 1.1500), "0455000": ("Phoenix", 1.2652 + 0.7745), "0458150": ("Queen Creek", 1.4648),
         "0465000": ("Scottsdale", 0.4642 + 0.0066 + 0.4267), "0471510": ("Surprise", 0.5534 + 0.3508), "0473000": ("Tempe", 0.8851 + 1.6775),
         "0474190": ("Tolleson", 1.5204 + 1.1556), "0482740": ("Wickenburg", 0.3856)}  # per $100 of net assessed value, FY2027
NO_TAX = ["Carefree", "Cave Creek", "Fountain Hills", "Guadalupe", "Litchfield Park", "Paradise Valley", "Youngtown"]


def parcels() -> gpd.GeoDataFrame:
    p = pd.concat([gpd.read_parquet(f) for f in sorted(glob.glob(str(DIR / "parcels" / "part_*.parquet")))], ignore_index=True)
    p = gpd.GeoDataFrame(p, geometry="geometry", crs=4326)
    p = p[p.geometry.notna() & ~p.geometry.is_empty].drop_duplicates("APN").to_crs(CRS)
    PH.city_limits()  # the Arizona places file
    pl = gpd.read_file(f"zip://{PH.DIR / 'tl_place_04.zip'}")
    pl = pl[pl["GEOID"].isin(RATES)][["GEOID", "geometry"]].to_crs(CRS)
    pts = gpd.GeoDataFrame({"i": p.index}, geometry=p.geometry.representative_point(), crs=CRS)
    hit = gpd.sjoin(pts, pl, predicate="within", how="inner").drop_duplicates("i").set_index("i")["GEOID"]
    p["place"] = hit.reindex(p.index)
    return p[p["place"].notna()].copy()


def lots(p: gpd.GeoDataFrame, rate: float) -> gpd.GeoDataFrame:
    """One city's lots, as phoenix.lots and phoenix.build make them: tax at the city's rate, exemptions from the Assessor's
    flag and use descriptions, groups and homes from the descriptions, stacked condominium outlines merged."""
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0.0)  # noqa: E731
    ud = p["PropertyUseDescription"].fillna("").astype(str).str.upper()
    exempt = p["ExemptStatus"].fillna("").str.strip().str.lower().eq("active")
    exempt |= ud.str.contains(r"^PROP TAX EX|EXEMPT|WORSHIP|RELIGIOUS|COUNTY |MUNICIPAL|STATE OWNED|FEDERAL|SCHOOL DIST", regex=True)
    q = gpd.GeoDataFrame({"tax": np.where(exempt, 0.0, num("AssessedLimitedPropertyValue") * rate / 100), "value": num("FullCashValue"),
                          "land": num("LandFullCashValue"), "built": num("ImprovementFullCashValue") > 0}, geometry=p.geometry.values, crs=CRS)
    d = p["PropertyUseDescription"].fillna("").astype(str).values
    q["desc"] = d
    q["group"] = [PH.group_of(x) for x in d]
    living = num("LivableArea_SqFt").values
    q["homes"] = [PH.homes_of(x, l) for x, l in zip(d, living)]
    q["floor"] = living * 0.092903
    q.loc[(q["tax"] <= 0) & ~q["group"].isin(["other", "farm"]), "group"] = "exempt"
    q.loc[q["group"].isin(["commercial", "industrial"]) & ~q["built"], "group"] = "vacant"
    q["geometry"] = q.geometry.make_valid().buffer(0)
    q = q[q.geometry.area > 0]
    ctr = q.geometry.centroid
    q["key"] = ((ctr.x / 2).round().astype("int64").astype(str) + "_" + (ctr.y / 2).round().astype("int64").astype(str) + "_"
                + (np.log(q.geometry.area.clip(lower=1)) * 100).round().astype("int64").astype(str))
    rank = {"exempt": 0, "other": 1, "farm": 2, "vacant": 3, "industrial": 4, "commercial": 5, "houses": 6, "plexes": 7, "condos": 8, "apartments": 9}
    a = q.sort_values("value", ascending=False).groupby("key").agg(
        tax=("tax", "sum"), value=("value", "sum"), land=("land", "sum"), built=("built", "any"), homes=("homes", "sum"), floor=("floor", "sum"),
        desc=("desc", "first"), group=("group", lambda s: max(s, key=lambda x: rank.get(x, 1)) if (s != "exempt").any() else "exempt"))
    out = gpd.GeoDataFrame(a.reset_index(), geometry=q.drop_duplicates("key").set_index("key").geometry.reindex(a.index).values, crs=CRS)
    out["taxed"] = out["tax"] > 0
    out["served"] = out["taxed"] & out["built"] & ~out["group"].isin(["vacant", "farm"])
    return out


def build() -> None:
    costs = json.loads((DIR / "member_costs_census2022.json").read_text())
    p_all = parcels()
    roads = PH.streets()
    parts, members = [], []
    for code, (name, rate) in sorted(RATES.items(), key=lambda kv: (kv[1][0] != "Phoenix", kv[1][0])):
        raw = p_all[p_all["place"].eq(code)]
        c = costs.get(code)
        if raw.empty or not c:
            print(f"  {name}: left out ({len(raw)} parcels, Census record {'found' if c else 'missing'})")
            continue
        p = lots(raw, rate)
        spend = {"streets": float(c["streets"]), "every_lot": float(c["every_lot"]), "taxed_lot": float(c["taxed_lot"])}
        x0, y0, x1, y1 = p.total_bounds
        rd = gpd.clip(gpd.GeoSeries(roads, crs=CRS).cx[x0 - 100:x1 + 100, y0 - 100:y1 + 100], p.geometry.buffer(60).union_all().simplify(20))
        cost, info = spread(p, rd, spend)
        k = p["tax"].sum() / cost.sum()
        p["cost"] = cost * k
        p["net"] = p["tax"] - p["cost"]
        p["cls"] = p["group"].map(PH.CLASS).fillna("other")
        p = classify(p, other_group="other", homes_by_lot=True)
        p["mun"] = code
        groups = groups_table(p, PH.LABELS)
        for r in groups:
            r["class"] = PH.CLASS.get(r["key"], "other")
        box = gpd.GeoSeries([p.geometry.union_all().envelope], crs=CRS).to_crs(4326).total_bounds
        members.append({"code": code, "name": name, "tax_total": float(p["tax"].sum()), "lot_ha": float(p.geometry.area.sum() / 1e4), "cost_to_tax": k,
                        "rate_per_100": rate, "budget": {**info, "census_2022": {k2: c[k2] for k2 in ("streets", "every_lot", "taxed_lot")}},
                        "groups": groups, "box": [round(float(v), 4) for v in box]})
        parts.append(p[[col for col in ["tax", "cost", "net", "value", "land", "cls", "group", "mun", "geometry", "homes", "floor", "sub"] if col in p]])
        houses = next((r for r in groups if r["key"] == "houses"), {})
        print(f"  {name}: {len(p):,} lots, tax ${p['tax'].sum() / 1e6:,.1f}M ({rate:.4f} per $100); houses {houses.get('ratio') or 0:.2f}", flush=True)
    p = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=CRS)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Greater Phoenix", "country": "United States", "centre": [33.45, -112.0], "year": 2026, "currency": "USD", "heights": False,
            "all_label": f"All {len(members)} cities and towns", "member_noun": "City",
            "members": [{"code": m["code"], "name": m["name"], "box": m["box"]} for m in members]}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, PH.LABELS)
    for r in groups:
        r["class"] = PH.CLASS.get(r["key"], "other")
    total = sum(m["budget"]["total"] for m in members)
    summary = {**{k: v for k, v in meta.items() if k != "members"}, "region": True, "members": members, "left_out_members": NO_TAX,
               "tax_total": float(p["tax"].sum()), "budget": {"total": float(total)}, "cost_to_tax": float(p["tax"].sum() / total), "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()), "cells_deficit": int((g.net < 0).sum()),
               "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Greater Phoenix: {len(members)} cities, {len(p):,} lots, tax ${summary['tax_total'] / 1e6:,.0f}M; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")


if __name__ == "__main__":
    build()
