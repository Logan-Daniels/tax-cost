"""Greater Washington on one map: the District of Columbia, Arlington and Fairfax counties in Virginia, and Montgomery and
Prince George's counties in Maryland, each with its own property tax and spending, spread over its own lots and
streets and scaled to its own tax, so each still adds up to zero. Alexandria, Falls Church and the City of Fairfax
publish no open assessment rolls and are left out.

- The District: dc.py's lots (each property's own tax) against its FY2027 local funds.
- Arlington and Fairfax: their 2026 assessments (Arlington's datahub API, Fairfax's Tax Administration layers,
  va_fetch.py) on their parcel outlines; each county's real property tax and spending by function for fiscal 2025 from
  the Virginia Auditor of Public Accounts' Comparative Report (Exhibits B, C and E): public works along the streets;
  parks, recreation and cultural and the debt service of general government (education's left out) over all lots;
  general government, judicial administration, public safety, health and human services and community development
  over taxed lots; education left out.
- Montgomery and Prince George's: SDAT's parcel points (as greater_baltimore.py) against their fiscal 2024 figures in
  Local Government Finances in Maryland (md_lgf.py). Their parks are the Maryland-National Capital Park and Planning
  Commission's, which levies its own tax, and are left out on both sides, as schools are.

Streets: the Census Bureau's TIGER/Line 2025 roads for the five jurisdictions. Homes: the District's appraisal
records, Arlington's property records (houses and condominium units one each, apartment buildings their units),
Fairfax's living units on residential land uses (its storage units, hotel rooms and nursing beds left out), SDAT's
units in Maryland.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.va_fetch      # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.greater_washington
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely

from ..common import classify, stack_agg, merge_stacked, RAW, WEB, grid, groups_table, spread, write_grid, write_json
from . import dc as DC
from . import greater_baltimore as GB

SLUG, CRS = "greater-washington", DC.CRS
FIPS = ["11001", "51013", "51059", "24031", "24033"]
KEEP = {"S1200", "S1400", "S1730"}
LABELS = {"other": "Transport, utilities and other", **DC.LABELS, "houses": "Houses and townhouses", "farm": "Agricultural", "exempt": "Exempt and public land"}
CLASS = {**DC.CLASS, "farm": "other", "exempt": "public", "vacant": "vacant", "other": "other"}


def apa(locality: str) -> dict:
    """A Virginia county's fiscal 2025 real property tax and spending by function, from the Comparative Report."""
    xl = pd.ExcelFile(RAW / "virginia" / "comparative_2025.xlsx")

    def county_row(sheet: str) -> tuple[pd.Series, list[str]]:
        x = pd.read_excel(xl, sheet, header=None)
        col1 = [str(v) for v in x.iloc[:, 1].tolist()]
        start = next(i for i, v in enumerate(col1) if "County of" in v)
        end = next(i for i, v in enumerate(col1) if "Town of" in v)
        hdr = [str(c).replace("\n", " ").strip() for c in x.iloc[start].tolist()]
        i = next(i for i in range(start + 1, end) if col1[i].strip() == locality)
        return x.iloc[i], hdr

    def col(row, hdr, starts):
        k = next(j for j, h in enumerate(hdr) if h.startswith(starts))
        return float(pd.to_numeric(row.iloc[k], errors="coerce") or 0)

    b, hb = county_row("Exhibit B")
    c, hc = county_row("Exhibit C")
    e, he = county_row("Exhibit E")
    fn = {k: col(c, hc, k) for k in ("General Government", "Judicial", "Public Safety", "Public Works", "Health and Human", "Parks, Recreation", "Community Development")}
    debt = sum(col(e, he, k) for k in ("Redemption of Debt   Stree", "Redemption of Debt   Other", "Debt Interest Costs   Stre", "Debt Interest Costs   Othe"))
    return {"property_tax": col(b, hb, "Real Property"), "streets": fn["Public Works"], "every_lot": fn["Parks, Recreation"] + debt,
            "taxed_lot": fn["General Government"] + fn["Judicial"] + fn["Public Safety"] + fn["Health and Human"] + fn["Community Development"],
            "lines": {**fn, "debt (general government)": debt}}


def arl_group(d: str) -> str:
    d = str(d)
    code = d[:3]
    if code in ("511", "512", "513", "514", "515", "528", "530"):
        return "houses"
    if code.startswith("6") and code not in ("630", "640"):
        return "condos"
    if code in ("311", "312", "313"):
        return "apartments"
    if code in ("510", "300", "301", "200", "201", "101") or "Vac" in d:
        return "vacant"
    if code.startswith(("1", "2", "4")):
        return "commercial"
    if code.startswith("7") or "Public Service" in d:
        return "other"
    if code in ("540", "630", "640"):
        return "other"  # homeowners' and condominium associations' common land, not valued
    return "exempt" if code.startswith(("8", "9")) else "other"


def arlington_lots() -> gpd.GeoDataFrame:
    prop = pd.read_parquet(RAW / "arlington" / "property.parquet")
    ass = pd.read_parquet(RAW / "arlington" / "assessment_2026.parquet").sort_values("assessmentDate").drop_duplicates("realEstatePropertyCode", keep="last")
    p = prop.merge(ass, on="realEstatePropertyCode", how="left")
    p["value"] = pd.to_numeric(p["totalValueAmt"], errors="coerce").fillna(0)
    p["land"] = pd.to_numeric(p["landValueAmt"], errors="coerce").fillna(0)
    p["built"] = pd.to_numeric(p["improvementValueAmt"], errors="coerce").fillna(0) > 0
    p["group"] = p["propertyClassTypeDsc"].map(arl_group)
    units = pd.to_numeric(p["numberOfUnitsCnt"], errors="coerce").fillna(0)
    p["homes"] = np.select([p["group"].eq("houses"), p["group"].eq("condos"), p["group"].eq("apartments")],
                           [np.where(p["propertyClassTypeDsc"].astype(str).str.startswith("515"), 2.0, 1.0), 1.0, units], 0.0)
    p["storeys"] = pd.to_numeric(p["storyHeightCnt"], errors="coerce").fillna(0)
    by = p.groupby("polygonId").agg(value=("value", "sum"), land=("land", "sum"), built=("built", "any"), homes=("homes", "sum"), storeys=("storeys", "max"),
                                    group=("group", lambda g: "condos" if (g == "condos").any() else g.mode().iat[0]))
    poly = gpd.read_parquet(RAW / "arlington" / "polygons.parquet").to_crs(CRS)
    poly = poly.dissolve(by="RPCMSTR").reset_index()
    out = poly.merge(by, left_on="RPCMSTR", right_index=True, how="left").fillna({"value": 0.0, "land": 0.0, "homes": 0.0, "storeys": 0.0, "built": False, "group": "exempt"})
    out["geometry"] = out.geometry.make_valid().buffer(0)
    print(f"Arlington: {len(prop):,} properties on {len(out):,} outlines; {by.index.isin(set(poly['RPCMSTR'])).mean() * 100:.1f}% of polygon ids placed")
    return out[out.geometry.area > 0].reset_index(drop=True)


FX_RES = ("Single-family", "Townhouse", "condominium", "Condominium", "apartments", "Apartments", "Duplex", "Multiplex")


def fx_group(d: str) -> str:
    d = str(d)
    if d.startswith(("Single-family", "Townhouse", "Duplex")):
        return "houses"
    if "condo" in d.lower() and "office" not in d.lower() and "commercial" not in d.lower():
        return "condos"
    if "apartment" in d.lower() or "Multiplex" in d:
        return "apartments"
    if d.startswith("Vacant"):
        return "vacant"
    if any(k in d for k in ("Recreation Fac,Parks(govt)", "Government", "School", "Church", "Cemetery", "Public")):
        return "exempt"
    if any(k in d.lower() for k in ("warehous", "industrial", "manufactur", "mini-ware")):
        return "industrial"
    if "open space" in d.lower() or "Common" in d:
        return "other"
    return "commercial"


def fairfax_lots() -> gpd.GeoDataFrame:
    par = gpd.read_parquet(RAW / "fairfax" / "parcels.parquet").to_crs(CRS)
    av = pd.read_parquet(RAW / "fairfax" / "assessed_2026.parquet").drop_duplicates("PARID")
    pd_ = pd.read_parquet(RAW / "fairfax" / "parcels_data.parquet").drop_duplicates("PARID")
    a = av.merge(pd_, on="PARID", how="left")
    a["value"], a["land"] = pd.to_numeric(a["APRTOT"], errors="coerce").fillna(0), pd.to_numeric(a["APRLAND"], errors="coerce").fillna(0)
    a["built"] = pd.to_numeric(a["APRBLDG"], errors="coerce").fillna(0) > 0
    a["group"] = a["LUC_DESC"].map(fx_group)
    a["homes"] = pd.to_numeric(a["LIVUNIT"], errors="coerce").fillna(0).where(a["group"].isin(["houses", "condos", "apartments"]), 0.0)
    par = par.dissolve(by="PIN").reset_index()
    out = par.merge(a[["PARID", "value", "land", "built", "group", "homes"]], left_on="PIN", right_on="PARID", how="left")
    out = out.fillna({"value": 0.0, "land": 0.0, "homes": 0.0, "built": False, "group": "exempt"})
    out["storeys"] = 0.0
    out["geometry"] = out.geometry.make_valid().buffer(0)
    out = out[out.geometry.area > 0].reset_index(drop=True)
    out, folded = merge_stacked(out, stack_agg(out), order="value")  # condominium units each carrying their building's parcel outline
    print(f"Fairfax: {len(a):,} assessed parcels on {len(out):,} outlines ({folded:,} stacked copies merged); {a['PARID'].isin(set(par['PIN'])).mean() * 100:.1f}% placed")
    return out


def roads() -> gpd.GeoDataFrame:
    parts = []
    for c in FIPS:
        f = RAW / "maryland" / f"tl_roads_{c}.zip"
        if not f.exists():
            r = requests.get(f"https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_{c}_roads.zip", timeout=600, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            f.write_bytes(r.content)
        r = gpd.read_file(f"zip://{f}")
        parts.append(r[r["MTFCC"].isin(KEEP)])
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=parts[0].crs).to_crs(CRS)


def build() -> None:
    lgf = json.loads((RAW / "maryland" / "lgf_summary_2024.json").read_text())
    rd = roads()
    members = [("DC", "District of Columbia"), ("ARL", "Arlington"), ("FFX", "Fairfax County"), ("MONT", "Montgomery"), ("PRIN", "Prince George's")]
    parts, out = [], []
    for code, name in members:
        if code == "DC":
            p, _ = DC.lots()
            p = p.to_crs(CRS).copy()
            p["storeys"] = 0.0
            spend = {"streets": DC.STREETS * 1e6, "every_lot": DC.EVERY_LOT * 1e6, "taxed_lot": (DC.TOTAL - DC.SCHOOLS - DC.STREETS - DC.EVERY_LOT) * 1e6}
            tax_total = float(p["tax"].sum())
            base = p["tax"]
        else:
            if code in ("MONT", "PRIN"):
                p = GB.county_lots(code).to_crs(CRS)  # the Maryland lots come in greater_baltimore's projection
                fin = lgf[name]
            else:
                p = arlington_lots() if code == "ARL" else fairfax_lots()
                fin = apa("Arlington" if code == "ARL" else "Fairfax")
            spend = {w: max(fin[w], 0.0) for w in ("streets", "every_lot", "taxed_lot")}
            tax_total = fin["property_tax"]
            base = p["value"].where(p["group"] != "exempt", 0.0)
        p["tax"] = base * tax_total / base.sum()
        p.loc[p["tax"] <= 0, "group"] = "exempt"
        p["taxed"] = p["tax"] > 0
        p["served"] = p["taxed"] & p["built"].astype(bool) & (p["group"] != "vacant")
        cost, info = spread(p, GB.clip(rd, p), spend)
        k = p["tax"].sum() / cost.sum()
        p["cost"] = cost * k
        p["net"] = p["tax"] - p["cost"]
        p["cls"] = p["group"].map(CLASS).fillna("other")
        p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
        p["mun"] = code
        groups = groups_table(p, LABELS)
        for x in groups:
            x["class"] = CLASS.get(x["key"], "other")
        box = gpd.GeoSeries([p.geometry.union_all().envelope], crs=CRS).to_crs(4326).total_bounds
        out.append({"code": code, "name": name, "tax_total": float(p["tax"].sum()), "lot_ha": float(p.geometry.area.sum() / 1e4), "cost_to_tax": k,
                    "budget": {**info, **spend}, "groups": groups, "box": [round(float(v), 4) for v in box]})
        parts.append(p[[c for c in ["tax", "cost", "net", "value", "land", "cls", "group", "mun", "geometry", "homes", "sub", "f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"] if c in p]])
        houses = next((x for x in groups if x["key"] == "houses"), {})
        print(f"  {name}: {len(p):,} lots, tax ${p['tax'].sum() / 1e6:,.1f}M, spending ${info['total'] / 1e6:,.1f}M "
              f"({info['placed_pct']:.0f}% of street points placed); houses {houses.get('ratio') or 0:.2f}; homes {p['homes'].sum():,.0f}", flush=True)
    p = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=CRS)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Greater Washington", "country": "United States", "centre": [38.9, -77.1], "year": 2026, "currency": "USD", "heights": False,
            "all_label": "All five", "member_noun": "Jurisdiction", "members": [{"code": x["code"], "name": x["name"], "box": x["box"]} for x in out]}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for x in groups:
        x["class"] = CLASS.get(x["key"], "other")
    total = sum(x["budget"]["total"] for x in out)
    summary = {**{k: v for k, v in meta.items() if k != "members"}, "region": True, "members": out, "tax_total": float(p["tax"].sum()),
               "budget": {"total": float(total)}, "cost_to_tax": float(p["tax"].sum() / total), "left_out": 0.0, "lot_ha": float(p.geometry.area.sum() / 1e4),
               "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()), "cells_deficit": int((g.net < 0).sum()),
               "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Greater Washington: {len(out)} members, {len(p):,} lots, tax ${summary['tax_total'] / 1e6:,.0f}M; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero")


if __name__ == "__main__":
    build()
