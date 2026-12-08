"""English city regions beyond London, on London's method (pipeline/cities/london.py; read its docstring first): each
region's councils as members of one region, the 2021 census output areas standing in for lots (parks, woods and water
cut out), homes from the VOA's council tax band counts at each band's 2026-27 council tax (MHCLG Table 9, the mayoral,
police and fire precepts included), business properties from the VOA's 2026 rating list at their postcodes, costs from
each council's 2026-27 budget by service (MHCLG RA) plus the region's police and fire bodies' spending shared by council
tax base, spread by the same rules. What differs from London is per region, below: its councils, the share of business
rates kept in the region, its police and fire bodies and its OpenStreetMap extract. The national files are London's.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.england_fetch greater-manchester west-midlands   # once
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.england greater-manchester west-midlands
"""
from __future__ import annotations

import sys
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json
from .london import BANDS, CLASS, CT11, CT31, GREEN, INDUSTRIAL, LABELS, MIN_OPEN, RA, RATIO, RHL, multiplier, num

CRS = 27700
NAT = RAW / "london"  # the national files, fetched with London
REGIONS = {
    "greater-manchester": {
        "name": "Greater Manchester", "centre": [53.4808, -2.2426],
        "lads": [f"E080000{i:02d}" for i in range(1, 11)],  # Bolton, Bury, Manchester, Oldham, Rochdale, Salford, Stockport, Tameside, Trafford, Wigan
        "business_share": 1.0,  # 100% retention (councils 99%, the GMCA's fire service 1%), confirmed for 2026-27
        "police_fire": ["E47000001"],  # Greater Manchester Combined Authority: the Mayor's police and fire
        "tax_note": "Greater Manchester’s tax here is council tax, the Mayor’s precepts included, and all of its business rates, which the region keeps.",
    },
    "west-midlands": {
        "name": "The West Midlands", "centre": [52.4862, -1.8904],
        "lads": [f"E080000{i:02d}" for i in range(25, 32)],  # Birmingham, Coventry, Dudley, Sandwell, Solihull, Walsall, Wolverhampton
        "business_share": 1.0,  # 100% retention (councils 99%, West Midlands Fire 1%), confirmed for 2026-27
        "police_fire": ["E31000044", "E23000014"],  # West Midlands Fire and Rescue Authority, West Midlands Police
        "tax_note": "The West Midlands’ tax here is council tax, the police and fire precepts included, and all of its business rates, which the region keeps.",
    },
    "merseyside": {
        "name": "Merseyside", "centre": [53.4084, -2.9916], "core": "Liverpool",
        "names": ["Knowsley", "Liverpool", "St. Helens", "Sefton", "Wirral"],
        "business_share": 1.0,  # the Liverpool City Region keeps 100% (extended for the 2026-27 settlement); its fire authority's 1% included
        "police_fire": ["E23000004", "E31000041"],  # Merseyside Police and Crime Commissioner, Merseyside Fire & Rescue Authority
        "tax_note": "Merseyside’s tax here is council tax, the police and fire precepts included, and all of its business rates, which the region keeps.",
    },
    "west-yorkshire": {
        "name": "West Yorkshire", "centre": [53.7997, -1.5492], "core": "Leeds",
        "names": ["Bradford", "Calderdale", "Kirklees", "Leeds", "Wakefield"],
        "business_share": 0.5,  # the national scheme: councils 49%, fire 1%; central government's 50% goes elsewhere
        "police_fire": ["E23000010", "E31000045"],  # West Yorkshire Police and Crime Commissioner (the Mayor's), West Yorkshire Fire & Rescue Authority
        "tax_note": "West Yorkshire’s tax here is council tax, the police and fire precepts included, and the half of business rates kept locally.",
    },
    "south-yorkshire": {
        "name": "South Yorkshire", "centre": [53.3811, -1.4701], "core": "Sheffield",
        "names": ["Barnsley", "Doncaster", "Rotherham", "Sheffield"],
        "business_share": 0.5,  # the national scheme: councils 49%, fire 1%
        "police_fire": ["E23000011", "E31000042"],  # South Yorkshire Police and Crime Commissioner, South Yorkshire Fire & Rescue Authority
        "tax_note": "South Yorkshire’s tax here is council tax, the police and fire precepts included, and the half of business rates kept locally.",
    },
}


REGIONS["west-of-england"] = {
    "name": "The West of England", "centre": [51.4545, -2.5879], "core": "Bristol",
    "names": ["Bath and North East Somerset UA", "Bristol, City of UA", "South Gloucestershire UA"],
    "business_share": 1.0,  # the West of England keeps 100% (extended for the 2026-27 settlement); Avon Fire's 1% included
    "police_fire": ["E23000036", "E31000001"],  # Avon and Somerset Police and Crime Commissioner, Avon Combined Fire Authority
    # both reach beyond the region's three councils, so it takes its share of each by council tax base
    "police_fire_areas": {"E23000036": ["Bath and North East Somerset UA", "Bristol, City of UA", "North Somerset UA", "Somerset UA", "South Gloucestershire UA"],
                          "E31000001": ["Bath and North East Somerset UA", "Bristol, City of UA", "North Somerset UA", "South Gloucestershire UA"]},
    "tax_note": "The West of England’s tax here is council tax, the police and fire precepts included, and all of its business rates, which the region keeps.",
}


def tidy(name: str) -> str:
    """A council's name as people say it: 'Bristol, City of UA' is Bristol."""
    name = str(name).removesuffix(" UA").strip()
    return name.split(",")[0] if name.endswith(", City of") else name


def lad_bases(names: list[str]) -> float:
    """The council tax base (band D equivalent homes) of the councils named, from the VOA's band counts."""
    ct = pd.read_csv(CT11, dtype=str, encoding="utf-8-sig")
    la = ct[(ct["geography"] == "LAUA") & ct["area_name"].isin(names)]
    if len(la) != len(names):
        raise SystemExit(f"council tax areas not found among {names}")
    return float(sum(num(la[f"band_{b}"]).sum() * RATIO[b] for b in BANDS))


def lad_codes(names: list[str]) -> list[str]:
    """Councils' codes from their names in the council tax file (codes change: Sheffield's did in 2023)."""
    ct = pd.read_csv(CT11, dtype=str, encoding="utf-8-sig", usecols=["geography", "ecode", "area_name"])
    m = dict(zip(ct.loc[ct["geography"] == "LAUA", "area_name"], ct.loc[ct["geography"] == "LAUA", "ecode"]))
    missing = [n for n in names if n not in m]
    if missing:
        raise SystemExit(f"no council tax area named {missing}; near: {[k for k in m if any(w in k for n in missing for w in n.split())][:8]}")
    return [m[n] for n in names]


def authorities(lads: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    ct = pd.read_csv(CT11, dtype=str, encoding="utf-8-sig")
    la = ct[(ct["geography"] == "LAUA") & ct["ecode"].isin(lads)]
    lsoa = ct[ct["geography"] == "LSOA"].copy()
    # each small area's council from the postcode directory: its names don't always match the councils' ("Bristol, City of UA")
    pc = pd.read_csv(zipfile.ZipFile(NAT / "onspd_aug2026.zip").open("Data/ONSPD_AUG_2026_UK.csv"), dtype=str, usecols=["lsoa21cd", "lad26cd"])
    pc = pc[pc["lad26cd"].isin(lads)].drop_duplicates("lsoa21cd")
    lsoa["la"] = lsoa["ecode"].map(dict(zip(pc["lsoa21cd"], pc["lad26cd"])))
    lsoa = lsoa[lsoa["la"].notna()].copy()
    for b in BANDS:
        lsoa[b] = num(lsoa[f"band_{b}"])
    t9 = pd.read_excel(NAT / "ct_levels_2026-27.ods", sheet_name="Table_9", engine="odf", header=2)
    t9 = t9[t9["ONS Code"].astype(str).isin(lads)].set_index("ONS Code")
    amount = pd.DataFrame({b: pd.to_numeric(t9[f"Band {b.upper()}" if b != "g" else "Band G "], errors="coerce") for b in BANDS})
    la = la.assign(name=la["ecode"].map(t9["Authority"]).map(tidy), ba=la["ba_code"]).set_index("ecode")[["name", "ba"]]
    lsoa["ct"] = sum(lsoa[b] * lsoa["la"].map(amount[b]) for b in BANDS)
    lsoa["base"] = sum(lsoa[b] * RATIO[b] for b in BANDS)
    t3 = pd.read_csv(CT31, dtype=str, encoding="utf-8-sig")
    t3 = t3[(t3["geography"] == "LSOA") & (t3["band"] == "All") & t3["ecode"].isin(lsoa["ecode"])].set_index("ecode")
    totals = [c for c in t3.columns if c.endswith("_total")]
    flats = num(t3["flat_mais_total"]) / sum(num(t3[c]) for c in totals).replace(0, np.nan)
    lsoa["flats"] = lsoa["ecode"].map(flats).fillna(0)
    return la, lsoa.set_index("ecode")[["la", "ct", "base", "flats"] + BANDS]


def businesses(ba: dict[str, str], lads: list[str], share: float) -> tuple[pd.DataFrame, dict]:
    z = zipfile.ZipFile(NAT / "ndr2026_listentries.zip")
    name = next(n for n in z.namelist() if n.endswith("baseline-csv.csv"))
    rows = pd.read_csv(z.open(name), sep="*", header=None, usecols=[1, 4, 5, 6, 14, 17], dtype=str, quoting=3, encoding="latin-1")
    rows.columns = ["ba", "code", "desc", "uarn", "postcode", "rv"]
    rows = rows[rows["ba"].isin(ba)].copy()
    rows["rv"] = num(rows["rv"])
    pc = pd.read_csv(zipfile.ZipFile(NAT / "onspd_aug2026.zip").open("Data/ONSPD_AUG_2026_UK.csv"), dtype=str, usecols=["pcds", "lad26cd", "oa21cd"])
    pc = pc[pc["lad26cd"].isin(lads)]
    rows["oa"] = rows["postcode"].astype(str).str.upper().str.strip().map(dict(zip(pc["pcds"], pc["oa21cd"])))
    desc = rows["desc"].astype(str).str.upper()
    rows["tax"] = rows["rv"] * multiplier(rows["rv"], desc.str.contains(RHL)) * share
    rows["industrial"] = desc.str.contains(INDUSTRIAL)
    info = {"properties": int(len(rows)), "rateable_value": float(rows["rv"].sum()), "placed_pct": float(rows["oa"].notna().mean() * 100),
            "placed_rv_pct": float(rows.loc[rows["oa"].notna(), "rv"].sum() / rows["rv"].sum() * 100), "share_kept": share}
    return rows[rows["oa"].notna()], info


def budgets(la: pd.DataFrame, lsoa: pd.DataFrame, bodies: list[str], areas: dict | None = None) -> dict[str, dict]:
    r = pd.read_excel(NAT / "ra_2026-27_part1.ods", sheet_name="RA_LA_Data_2026-27", engine="odf", header=None)
    d = r.iloc[10:].copy()
    d.columns = range(d.shape[1])
    def val(row, c) -> float:
        v = pd.to_numeric(row[c], errors="coerce")
        return 0.0 if pd.isna(v) else float(v) * 1000
    codes = d[1].astype(str).str.strip()
    police_fire = 0.0
    base = lsoa.groupby("la")["base"].sum()
    for b in bodies:  # the region's police and fire spending, shared over its councils by council tax base, as the GLA's is in London
        row = d[codes == b].iloc[0]
        whole = val(row, RA["police"]) + val(row, RA["fire"])
        share = base.sum() / lad_bases(areas[b]) if areas and b in areas else 1.0  # a body covering more than the region
        police_fire += whole * share
        print(f"  {str(row[2]).strip()}: £{whole / 1e6:,.0f}M, {share * 100:.0f}% to this region")
    rows = {code: d[codes == code].iloc[0] for code in la.index}
    have = {code: {k: val(r, c) for k, c in RA.items()} for code, r in rows.items()
            if pd.to_numeric(pd.Series([r[c] for c in RA.values()]), errors="coerce").notna().any()}
    per = {k: sum(v[k] for v in have.values()) / base[list(have)].sum() for k in RA}
    out = {}
    for code in la.index:
        imputed = code not in have
        v = have.get(code) or {k: per[k] * base[code] for k in RA}
        streets = max(v["highways"], 0) + max(v["environment"], 0)
        every = max(v["cultural"], 0)
        rest = sum(x for k, x in v.items() if k not in ("highways", "environment", "cultural"))
        pf = police_fire * base[code] / base.sum()
        out[code] = {"streets": streets, "every_lot": every, "taxed_lot": max(rest, 0) + pf, "services": v, "police_fire": pf, "imputed": imputed}
        if imputed:
            print(f"  {la.loc[code, 'name']}: no 2026-27 return; services estimated from the other councils, £{sum(v.values()) / 1e6:,.0f}M")
    return out


def open_land(oa: gpd.GeoDataFrame, extracts) -> gpd.GeoDataFrame:
    """As London's: each output area split into its built part and its parks, woods and water of half a hectare or more."""
    box = gpd.GeoSeries([shapely.box(*oa.to_crs(4326).total_bounds)], crs=4326)
    read = lambda layer: gpd.GeoDataFrame(pd.concat([gpd.read_file(f"zip://{x}!{layer}", columns=["osm_id", "fclass"], mask=box) for x in extracts],
                                                    ignore_index=True).drop_duplicates("osm_id"), geometry="geometry")
    green, water = read("gis_osm_landuse_a_free_1.shp"), read("gis_osm_water_a_free_1.shp")
    o = pd.concat([green[green["fclass"].isin(GREEN)], water], ignore_index=True).to_crs(CRS)
    o = o[o.geometry.area >= MIN_OPEN]
    gi, oi = np.asarray(shapely.make_valid(o.geometry.values)), np.asarray(shapely.make_valid(oa.geometry.values))  # both sides valid: some output areas aren't
    ai, gj = shapely.STRtree(gi).query(oi, predicate="intersects")
    pieces = gpd.GeoDataFrame({"oa": ai}, geometry=shapely.intersection(oi[ai], gi[gj]), crs=CRS)
    pieces = pieces[pieces.geometry.area > 0]
    opened = pieces.dissolve(by="oa").geometry
    built = oa.copy()
    built.loc[opened.index, "geometry"] = shapely.difference(oi[opened.index], opened.values)
    built = built[built.geometry.area > 1]
    parks = oa.loc[opened.index, ["OA21CD", "LSOA21CD", "la"]].copy()
    parks = gpd.GeoDataFrame(parks, geometry=opened.values, crs=CRS)
    parks = parks[parks.geometry.area >= MIN_OPEN / 5]
    for c in ("households", "ct", "nndr", "rv", "ind_rv", "tax", "value", "land", "flats"):
        parks[c] = 0.0
    parks["group"], parks["taxed"], parks["served"] = "parks", False, False
    lost = oa.index[(oa["tax"] > 0) & ~oa.index.isin(built.index)]
    built = pd.concat([built, oa.loc[lost]])
    return gpd.GeoDataFrame(pd.concat([built, parks], ignore_index=True), geometry="geometry", crs=CRS)


def build(slug: str) -> None:
    spec, d = dict(REGIONS[slug]), RAW / slug
    if "lads" not in spec:
        spec["lads"] = lad_codes(spec["names"])
    extracts = sorted(d.glob(f"{slug}-osm*.shp.zip"))  # one, or several for a region Geofabrik splits
    la, lsoa = authorities(spec["lads"])
    biz, binfo = businesses(dict(zip(la["ba"], la.index)), spec["lads"], spec["business_share"])
    hh = pd.read_csv(NAT / "ts041" / "census2021-ts041-oa.csv")
    hh = dict(zip(hh["geography code"], hh.iloc[:, -1]))
    oa = gpd.read_parquet(d / "oa2021.parquet")
    oa = oa[oa["LSOA21CD"].isin(lsoa.index)].to_crs(CRS).reset_index(drop=True)
    oa["households"] = oa["OA21CD"].map(hh).fillna(0)
    share = oa["households"] / oa.groupby("LSOA21CD")["households"].transform("sum").replace(0, np.nan)
    area = pd.Series(oa.geometry.area.values, index=oa.index)
    share = share.fillna(area / area.groupby(oa["LSOA21CD"]).transform("sum"))
    oa["la"] = oa["LSOA21CD"].map(lsoa["la"])
    oa["ct"] = oa["LSOA21CD"].map(lsoa["ct"]) * share
    oa["flats"] = oa["LSOA21CD"].map(lsoa["flats"])
    by = biz.groupby("oa").agg(nndr=("tax", "sum"), rv=("rv", "sum"), ind_rv=("rv", lambda s: s[biz.loc[s.index, "industrial"]].sum()))
    oa = oa.join(by, on="OA21CD").fillna({"nndr": 0.0, "rv": 0.0, "ind_rv": 0.0})
    oa["tax"] = oa["ct"] + oa["nndr"]
    oa["group"] = np.where(oa["tax"] <= 0, "exempt", np.where(oa["nndr"] > oa["ct"], np.where(oa["ind_rv"] > oa["rv"] / 2, "industrial", "commercial"),
                                                            np.where(oa["flats"] >= 0.5, "flats", "houses")))
    oa["value"], oa["land"] = 0.0, 0.0
    oa["taxed"] = oa["tax"] > 0
    oa["served"] = oa["taxed"]
    whole = oa.geometry.area.sum()
    oa = open_land(oa, extracts)
    oa["homes"] = oa["households"]
    print(f"{spec['name']}: {len(la)} councils, {len(lsoa):,} small areas; open land cut out: {oa.loc[oa['group'] == 'parks'].geometry.area.sum() / whole * 100:.1f}% of the output areas' area")
    mask = gpd.GeoSeries([shapely.box(*oa.to_crs(4326).total_bounds)], crs=4326)  # a box: cutting out open land can leave invalid pieces
    roads = pd.concat([gpd.read_file(f"zip://{x}!gis_osm_roads_free_1.shp", columns=["osm_id", "fclass"], mask=mask) for x in extracts], ignore_index=True)
    roads = gpd.GeoDataFrame(roads.drop_duplicates("osm_id"), geometry="geometry").to_crs(CRS)
    roads = roads[roads["fclass"].isin(["primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "service"])]
    money = budgets(la, lsoa, spec["police_fire"], spec.get("police_fire_areas"))
    parts, members = [], []
    for code, row in la.iterrows():
        p = oa[oa["la"] == code].reset_index(drop=True)
        shape = shapely.union_all(shapely.make_valid(p.geometry.values))
        s = gpd.clip(roads, shape).geometry
        b = money[code]
        cost, info = spread(p, s, {w: b[w] for w in ("streets", "every_lot", "taxed_lot")})
        p["cost"] = cost
        p["cls"] = p["group"].map(CLASS)
        p = classify(p, other_group="other", homes_by_lot=False)  # subgroups; transport and utilities to other
        p["mun"] = code
        parts.append(p)
        members.append({"code": code, "name": row["name"], "info": info, "b": b, "shape": shape})
    # business rates are pooled across the region and police and fire are the region's, so it's scaled as one, like London
    k = sum(p["tax"].sum() for p in parts) / sum(p["cost"].sum() for p in parts)
    for p, mm in zip(parts, members):
        code, info, b, shape = mm["code"], mm["info"], mm["b"], mm["shape"]
        row = la.loc[code]
        p["cost"] *= k
        p["net"] = p["tax"] - p["cost"]
        groups = groups_table(p, LABELS)
        for r in groups:
            r["class"] = CLASS.get(r["key"], "other")
        box = gpd.GeoSeries([shape.envelope], crs=CRS).to_crs(4326).total_bounds
        mm.clear()
        mm.update({"code": code, "name": row["name"], "tax_total": float(p["tax"].sum()), "council_tax": float(p["ct"].sum()),
                   "business_rates": float(p["nndr"].sum()), "lot_ha": float(p.geometry.area.sum() / 1e4), "cost_to_tax": k,
                   "cost_total": float(p["cost"].sum()), "net_total": float(p["net"].sum()),
                   "budget": {**info, "services": b["services"], "police_fire": b["police_fire"], "imputed": b["imputed"]}, "groups": groups,
                   "box": [round(float(v), 4) for v in box]})
        houses = next((r for r in groups if r["key"] == "houses"), None)
        flats = next((r for r in groups if r["key"] == "flats"), None)
        print(f"  {row['name']}: net £{p['net'].sum() / 1e6:+,.0f}M; {len(p):,} output areas, council tax £{p['ct'].sum() / 1e6:,.0f}M, business rates £{p['nndr'].sum() / 1e6:,.0f}M, "
              f"spending £{info['total'] / 1e6:,.0f}M ({info['placed_pct']:.0f}% of street points placed); houses {(houses or {}).get('ratio') or 0:.2f}, flats {(flats or {}).get('ratio') or 0:.2f}")
    p = gpd.GeoDataFrame(pd.concat([q[[c for c in ["tax", "cost", "net", "value", "land", "cls", "group", "mun", "geometry", "homes", "sub", "f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"] if c in q]] for q in parts], ignore_index=True),
                         geometry="geometry", crs=CRS)
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": slug, "name": spec["name"], "country": "United Kingdom", "centre": spec["centre"], "year": 2026, "currency": "GBP",
            "heights": False, "member_noun": "Council", **({"core": spec["core"]} if spec.get("core") else {}), "all_label": f"All of {spec['name'].replace('The ', 'the ', 1)} ({len(members)} councils)",
            "tax_note": spec["tax_note"], "members": [{"code": m["code"], "name": m["name"], "box": m["box"]} for m in members]}
    write_grid(g, CRS, WEB / slug / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    total = sum(m["budget"]["total"] for m in members)
    summary = {**{k: v for k, v in meta.items() if k != "members"}, "region": True, "members": members,  # a metro region, not in the city tables as London is
               
               "tax_total": float(p["tax"].sum()), "budget": {"total": float(total)}, "businesses": binfo,
               "cost_to_tax": float(p["tax"].sum() / total), "left_out": 0.0, "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)),
               "cells_surplus": int((g.net > 0).sum()), "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()),
               "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / slug / "summary.json", summary, pretty=True)
    print(f"{spec['name']}: tax £{summary['tax_total'] / 1e6:,.0f}M (business properties {binfo['properties']:,}, {binfo['placed_rv_pct']:.1f}% of rateable value placed); "
          f"{len(g):,} squares, {summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax £{r['tax_ha']:,.0f}/ha, cost £{r['cost_ha']:,.0f}/ha, balance £{r['net_ha']:,.0f}/ha on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    for s in sys.argv[1:] or list(REGIONS):
        build(s)
