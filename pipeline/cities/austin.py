"""Austin: every parcel's City property tax for tax year 2026 (FY2026-27) against the City's FY2027 General Fund and
general obligation debt service, spread as in DECISIONS.md.

Travis Central Appraisal District's 2026 certified roll gives each property's taxable value for the City of Austin
(entity 02) after its exemptions (the 20% general homestead, over-65, disabled and veterans' exemptions and the 10%
homestead cap), so each property's tax is that value times 0.579948% (adopted August 12, 2026); the City has adopted no
tax ceiling (no property carries one). Real property only: business personal property ($64.5M) and mobile homes
($1.3M) aren't on the parcels. The City's small Williamson and Hays County parts aren't in TCAD's roll.

Costs: the FY2027 General Fund by department (Open Budget, $1,566.4M) and the General Obligation Debt Service Fund
($320.0M). Parks and Recreation and debt over every lot; the rest (police, fire, EMS, health, the library, homeless
services and the offices) over taxed lots with buildings. Streets are kept from the Transportation User Fee and its
fund, outside the General Fund and the property tax, so the street pool is empty; Austin Energy, Austin Water and
Austin Resource Recovery are enterprises.

Lots: TCAD's parcels inside the City (Travis County's TCAD_public layer, whose taxing units include the City's 02), joined on
the property id, and those with no City row on the roll are exempt land; condominium units, which have no
parcel of their own, join their regime's parcel by geographic id, and what still has no parcel (condominium regimes, mostly: TCAD's public layer leaves
their land unattributed) is placed by address in the unattributed parcel there, a regime's units together. Homes: one per house or condominium, two to four
per plex by its code, and for multifamily one per 900 square feet of 85% of the floors in TCAD's improvement detail.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.austin
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "austin", 26914  # NAD83 / UTM zone 14N
DIR = RAW / SLUG
RATE = 0.579948 / 100
GF_TOTAL, DEBT = 1566.4, 320.0  # $M
PARKS = 141.0
STREETS, EVERY_LOT = 0.0, PARKS + DEBT
TOTAL = GF_TOTAL + DEBT
TIGER = "https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_48453_roads.zip"
KEEP = {"S1200", "S1400", "S1730"}
GROUP = {"A1": "houses", "A2": "houses", "A3": "houses", "A9": "commercial", "A4": "condos", "A5": "condos", "B1": "apartments", "B5": "apartments",
         "B2": "plexes", "B3": "plexes", "B4": "plexes", "C1": "vacant", "C2": "vacant", "O1": "vacant", "S1": "commercial", "D1": "farm", "D2": "farm",
         "D3": "farm", "E1": "farm", "E2": "farm", "E3": "farm", "F1": "commercial", "F3": "commercial", "F4": "commercial", "F5": "commercial",
         "F2": "industrial", "X": "exempt"}
LABELS = {"houses": "Houses", "condos": "Condominiums", "plexes": "Duplexes to fourplexes", "apartments": "Apartment buildings", "commercial": "Commercial",
          "industrial": "Industrial", "exempt": "Exempt and public land", "vacant": "Vacant land and builders' lots", "farm": "Farms and ranches",
          "other": "Utilities and other"}
CLASS = {"houses": "houses", "condos": "multi", "plexes": "multi", "apartments": "multi", "commercial": "commercial", "industrial": "industrial",
         "exempt": "public", "vacant": "vacant", "farm": "other", "other": "other"}
FLOORS = {"1st Floor", "2nd Floor", "3rd Floor", "4th Floor", "5th Floor", "Additional Floor"}


def roll() -> pd.DataFrame:
    e = pd.read_parquet(DIR / "city_entity.parquet")
    p = pd.read_parquet(DIR / "city_property.parquet").drop_duplicates("prop_id")
    for c in ("taxable_val", "market_value", "freeze_ceiling"):
        e[c] = pd.to_numeric(e[c], errors="coerce").fillna(0.0)
    m = e.merge(p[["prop_id", "prop_type_cd", "imprv_state_cd", "land_state_cd", "geo_id"]], on="prop_id", how="left", suffixes=("", "_p"))
    m = m[m["prop_type_cd"].fillna("").str.strip().eq("R")].copy()
    m["tax"] = m["taxable_val"] * RATE
    frozen = m["freeze_ceiling"] > 0  # none in 2026; kept should the City adopt a ceiling
    m.loc[frozen, "tax"] = np.minimum(m.loc[frozen, "tax"], m.loc[frozen, "freeze_ceiling"])
    sc = m["imprv_state_cd"].fillna("").str.strip()
    sc = sc.where(sc.ne(""), m["land_state_cd"].fillna("").str.strip()).str[:2].str.strip()
    m["state"] = sc
    m["group"] = sc.map(GROUP).fillna("other")
    m["desc"] = sc.map(lambda c: "utility" if str(c).startswith("J") else {"F2": "industrial", "F4": "commercial condominium", "C1": "vacant lot"}.get(str(c), ""))
    # land with no improvements: commercial and industrial land valued for farming (agricultural use value) is farmland, and
    # the rest without a building is vacant land, as in the other cities (TCAD's PROP.TXT values, austin_fetch values)
    vf = DIR / "city_values.parquet"
    if vf.exists():
        v = pd.read_parquet(vf)
        for c in ("land_hstd_val", "land_non_hstd_val", "imprv_hstd_val", "imprv_non_hstd_val", "ag_use_val"):
            v[c] = pd.to_numeric(v[c], errors="coerce").fillna(0.0)
        v = v.set_index(v["prop_id"].astype(str).str.lstrip("0"))
        key = m["prop_id"].astype(str).str.strip().str.lstrip("0")
        imprv = key.map(v["imprv_hstd_val"] + v["imprv_non_hstd_val"]).fillna(-1)
        ag = key.map(v["ag_use_val"]).fillna(0)
        bare = m["group"].isin(["commercial", "industrial"]) & imprv.eq(0)
        m.loc[bare & (ag > 0), "group"] = "farm"
        m.loc[bare & (ag <= 0), "group"] = "vacant"
        m.attrs["bare_commercial"] = {"farm": int((bare & (ag > 0)).sum()), "vacant": int((bare & (ag <= 0)).sum())}
    m.loc[m["group"].ne("exempt") & sc.str.startswith("J"), "group"] = "other"
    d = pd.read_parquet(DIR / "multifamily_detail.parquet")
    floor = d[d["det_type"].isin(FLOORS)].groupby("prop_id")["area"].sum()
    m["prop_id"] = m["prop_id"].str.strip()
    flats = (m["prop_id"].map(floor).fillna(0) * 0.85 / 900).round().clip(lower=5)
    m["homes"] = np.select([m["group"].isin(["houses", "condos"]), sc.eq("B2"), sc.eq("B3"), sc.eq("B4"), m["group"].eq("apartments")],
                           [1.0, 2.0, 3.0, 4.0, flats], 0.0)
    m["geo"] = m["geo_id"].fillna("").str.strip()
    m = m.join(floor_uses(), on=m["prop_id"].astype(str).str.strip().str.lstrip("0"))
    for k in FLOOR_KEYS:
        m[k] = m[k].fillna(0.0)
    return m


FLOOR_KEYS = ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth")


def floor_uses() -> pd.DataFrame:
    """Each property's floor space by use (common.FLOOR_USES, square feet): its buildings' floors (IMP_DET: 1st to nth floor,
    additional floors, mezzanines, finished basements) by the building's type (IMP_INFO: 1 FAM DWELLING, HIRISE CONDO/APT,
    OFFICE (SMALL), STRIP CTR, WAREHOUSE <20000...), and its parking garages, above or below ground, as parking; an office
    and retail building is shared evenly. From austin_fetch improvements."""
    i = pd.read_parquet(DIR / "city_improvements.parquet")
    d = pd.read_parquet(DIR / "city_details.parquet")
    for x in (i, d):
        x["imprv_id"] = x["imprv_id"].astype(str).str.strip()
    typ = i.set_index(["prop_id", "imprv_id"])["imprv_type_desc"].fillna("").str.upper().str.strip()
    d["typ"] = pd.MultiIndex.from_frame(d[["prop_id", "imprv_id"]]).map(typ).fillna("")
    code, desc = d["det_type"].fillna("").str.strip().str.upper(), d["det_desc"].fillna("").str.upper()
    floor = code.str.match(r"^(\d+(ST|ND|RD|TH)|ADDL|MEZZ|FBSMT)$")
    park = desc.str.contains("PARKING")
    w = d["typ"]
    has = lambda pat: w.str.contains(pat, regex=True)  # noqa: E731
    cat = np.select([park, has("DWELL|TOWNHOME|CONDO|APART|APT|MOHO|LIVING QUARTER|FOURPLEX|TRIPLEX|DUPLEX|FAM"), has("OFF/RETAIL"), has("HOTEL|MOTEL"),
                     has("OFFICE|BANK|MEDICAL"), has("WAREHOUSE|INDL|INDUST|MANUF|FLEX|STORAGE"), has("PARKING"),
                     has("STORE|STRIP|RESTAURANT|FAST FOOD|CONVENIENCE|BAR|SHOP|RETAIL|SVC|SERVICE|AUTO|COMMERCIAL|COMMCL|MARKET|GROCERY")],
                    ["f_par", "f_res", "mixed", "f_hot", "f_off", "f_ind", "f_par", "f_ret"], "f_oth")
    keep = floor | park
    a = d.loc[keep, "area"].values
    rows = pd.DataFrame({"prop_id": d.loc[keep, "prop_id"].values, "cat": cat[keep.values], "a": a})
    out = rows[rows["cat"] != "mixed"].pivot_table(index="prop_id", columns="cat", values="a", aggfunc="sum", fill_value=0)
    mixed = rows[rows["cat"] == "mixed"].groupby("prop_id")["a"].sum()
    for k in FLOOR_KEYS:
        if k not in out:
            out[k] = 0.0
    out = out.reindex(out.index.union(mixed.index), fill_value=0.0)
    out["f_off"] += mixed.reindex(out.index).fillna(0) / 2
    out["f_ret"] += mixed.reindex(out.index).fillna(0) / 2
    return out[list(FLOOR_KEYS)]


def lots() -> gpd.GeoDataFrame:
    m = roll()
    g = gpd.read_parquet(DIR / "parcels.parquet").to_crs(CRS)
    g["pid"] = pd.to_numeric(g["PROP_ID"], errors="coerce").astype("Int64").astype(str)
    g["geo"] = g["geo_id"].fillna("").astype(str).str.strip()
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    g = g.drop_duplicates("pid")
    g0 = g.copy()
    by_pid = set(g["pid"])
    m["pid"] = pd.to_numeric(m["prop_id"], errors="coerce").astype("Int64").astype(str)
    m["parcel"] = np.where(m["pid"].isin(by_pid), m["pid"], None)
    # condominium units have no parcel: their regime's parcel shares the geographic id's first ten characters
    geo10 = g.assign(g10=g["geo"].str[:10]).drop_duplicates("g10").set_index("g10")["pid"]
    miss = m["parcel"].isna()
    m.loc[miss, "parcel"] = m.loc[miss, "geo"].str[:10].map(geo10)
    # condominium regimes (and some newer accounts) have no parcel in TCAD's public layer under their ids: their land is in
    # the layer's unattributed parcels (no geographic id). Each property still unplaced is located by its address (the
    # parcel on the same street and zip code with the nearest number) and put in the unattributed parcel there, or the
    # nearest within 80 m; every unit of a regime (one geographic id) then goes where most of its units went
    blank = g0[g0["geo"].eq("")][["pid", "geometry"]]
    miss = m["parcel"].isna()
    if miss.any() and len(blank):
        sit = pd.read_parquet(DIR / "roll_situs.parquet")
        q = pd.read_parquet(DIR / "parcel_situs.parquet").drop_duplicates("PROP_ID")
        q["pid"] = pd.to_numeric(q["PROP_ID"], errors="coerce").astype("Int64").astype(str)
        named = g.merge(q[["pid", "situs_num", "situs_street", "situs_zip"]], on="pid", how="left")
        named["n"] = pd.to_numeric(named["situs_num"], errors="coerce")
        named["street"] = named["situs_street"].fillna("").str.upper().str.strip()
        named["zip"] = named["situs_zip"].fillna("").astype(str).str[:5]
        named = named[named["n"].notna() & named["geo"].ne("")]
        named["pt"] = named.geometry.representative_point()
        by = {k: d for k, d in named.groupby(["street", "zip"])}
        x = m.loc[miss, ["pid", "geo"]].merge(sit.rename(columns={"prop_id": "pid"}), on="pid", how="left")
        x["n"] = pd.to_numeric(x["num"], errors="coerce")
        pts = []
        for st, zp, n in zip(x["street"].fillna("").str.upper().str.strip(), x["zip"].fillna("").astype(str).str[:5], x["n"]):
            d = by.get((st, zp))
            pts.append(None if d is None or pd.isna(n) else d.at[(d["n"] - n).abs().idxmin(), "pt"])
        x["geometry"] = pts
        loc = gpd.GeoDataFrame(x[x["geometry"].notna()], geometry="geometry", crs=CRS)
        j = gpd.sjoin_nearest(loc, blank.rename(columns={"pid": "bpid"}), how="left", max_distance=80)
        j = j[~j.index.duplicated()]
        put = j.dropna(subset=["bpid"]).drop_duplicates("pid").set_index("pid")["bpid"]  # a property with several owners is one property
        regime = j.dropna(subset=["bpid"]).groupby("geo")["bpid"].agg(lambda s: s.mode().iat[0])
        m.loc[miss, "parcel"] = m.loc[miss, "pid"].map(put)
        miss = m["parcel"].isna()
        m.loc[miss, "parcel"] = m.loc[miss, "geo"].map(regime)
        # the unattributed parcels are already in g; those that now hold City properties count as inside the City below
    m.attrs["unplaced"] = {"properties": int(m["parcel"].isna().sum()), "tax": float(m.loc[m["parcel"].isna(), "tax"].sum())}
    m = m[m["parcel"].notna()]
    rank = {"exempt": 0, "other": 1, "farm": 2, "vacant": 3, "industrial": 4, "commercial": 5, "houses": 6, "plexes": 7, "condos": 8, "apartments": 9}
    a = m.groupby("parcel").agg(desc=("desc", "first"), tax=("tax", "sum"), value=("market_value", "sum"), homes=("homes", "sum"), n=("tax", "size"),
                                group=("group", lambda s: max(s, key=lambda x: rank.get(x, 1)) if (s != "exempt").any() else "exempt"),
                                **{k: (k, "sum") for k in FLOOR_KEYS})
    # every parcel inside the City (its taxing units include 02) is a lot; those with no City row on the roll (exempt and
    # public land: the roll lists no City row for wholly exempt property) pay nothing
    inside = g["entities"].fillna("").astype(str).str.replace(" ", "").str.split(",").apply(lambda x: "02" in x) | g["pid"].isin(a.index)
    p = g[inside].merge(a, left_on="pid", right_index=True, how="left")[["pid", "tax", "value", "homes", "n", "group", "desc", *FLOOR_KEYS, "geometry"]]
    for c in ("tax", "value", "homes", "n", *FLOOR_KEYS):
        p[c] = p[c].fillna(0.0)
    p["group"] = p["group"].fillna("exempt")
    p["land"] = 0.0
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    p.loc[(p["tax"] <= 0) & ~p["group"].isin(["other"]), "group"] = "exempt"
    p.attrs.update(m.attrs)
    return p


def streets() -> gpd.GeoSeries:
    f = DIR / "tl_roads_48453.zip"
    if not f.exists():
        r = requests.get(TIGER, timeout=600, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        f.write_bytes(r.content)
    r = gpd.read_file(f"zip://{f}")
    return r[r["MTFCC"].isin(KEEP)].to_crs(CRS).geometry


def build() -> None:
    p = lots()
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & ~p["group"].isin(["vacant", "farm"])
    spend = {"streets": STREETS * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TOTAL - STREETS - EVERY_LOT) * 1e6}
    rd = streets()
    x0, y0, x1, y1 = p.total_bounds
    rd = gpd.clip(gpd.GeoSeries(rd, crs=CRS).cx[x0 - 100:x1 + 100, y0 - 100:y1 + 100], p.geometry.buffer(60).union_all().simplify(20))
    cost, info = spread(p, rd, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Austin", "country": "United States", "centre": [30.28, -97.74], "year": 2026, "currency": "USD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups,
               "unplaced": p.attrs.get("unplaced")}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Austin: tax ${summary['tax_total'] / 1e6:,.0f}M on {len(p):,} lots (not placed: {p.attrs['unplaced']['properties']:,} properties, "
          f"${p.attrs['unplaced']['tax'] / 1e6:,.1f}M); budget spread ${info['total'] / 1e6:,.0f}M; cost to tax {k:.3f}; {len(g):,} squares, "
          f"{summary['cells_surplus']:,} above zero; homes {p['homes'].sum():,.0f}")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
