"""Edmonton: every assessed property's 2026 municipal property tax, from the City's 2026 assessment roll (Property
Assessment Data, Current Calendar Year) and Bylaw 21442's municipal rates, against the City's 2026 tax-supported
operating budget as approved (open data, by branch and program), spread as in DECISIONS.md.

Edmonton's open data have assessment parcels as points with their areas, not outlines, so, as with the Quebec rolls,
each parcel is drawn as a square of its own area around its point, and each assessed account is joined to the nearest
parcel point; parcels with no account (parks, schools, City and Crown land) are untaxed. Groups come from the tax
class: Residential (houses, or condominiums where a parcel holds several suites), Other Residential (apartment
buildings of four or more units), Non-Residential (commercial and industrial together: the roll doesn't split them),
Farmland. Spending, as for Calgary: Parks and Roads Services' road programs and Neighbourhood Renewal along the
streets; parks and urban forestry, sport and recreation, river valley parks and capital project financing (debt charges
and the transfer to capital) over all lots; everything else, transit included, over taxed lots with buildings.
Utilities and enterprises are left out. The tax is scaled to the 2026 budget's taxation revenues, $2,469.9 million. Parcel squares
are clipped back from the City's park and river outlines, and the parks are added as untaxed land. Streets: the City's Road Network,
railways and provincial roads left out.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.edmonton
"""
from __future__ import annotations

import io

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ..common import classify, census_homes, statcan_das, RAW, WEB, grid, groups_table, spread, write_grid, write_json, fill_land

SLUG, CRS = "edmonton", 32612  # WGS 84 / UTM zone 12N
DIR = RAW / SLUG
ASSESS = "https://data.edmonton.ca/api/views/q7d6-ambg/rows.csv?accessType=DOWNLOAD"
PARCELS = "https://data.edmonton.ca/api/views/dm3i-bp8w/rows.csv?accessType=DOWNLOAD"
ROADS = "https://data.edmonton.ca/api/geospatial/9j8t-zm52?method=export&format=GeoJSON"
BUDGET = "https://data.edmonton.ca/resource/da9s-v9j8.json"
PARKS = "https://data.edmonton.ca/api/geospatial/gdd9-eqv9?method=export&format=GeoJSON"
WATER = "https://data.edmonton.ca/api/geospatial/ndtw-vdfy?method=export&format=GeoJSON"  # Hydrographic Features (Rivers and Lakes)
BOUNDARY = "https://data.edmonton.ca/resource/qqvh-dp5m.geojson"  # City of Edmonton - Corporate Boundary (current)
CITY_TAX = 2_469.9e6  # the 2026 budget's taxation revenues (open data, Approved Operating Budget - Revenues): the roll times the rates comes ~10% higher
RATE = {"Residential": 0.0077419, "Other Residential": 0.0082064, "Mature Area Derelict Residential": 0.0252216,
        "Non Residential": 0.0252216, "Farmland": 0.0077419}  # Bylaw 21442, 2026 municipal rates
LABELS = {"industrial": "Industrial (in industrial zones)", "other": "Transport, utilities and other", "houses": "Houses", "condos": "Condominiums", "apartments": "Apartment buildings (four or more units)",
          "commercial": "Commercial and other non-residential", "farm": "Farmland", "exempt": "Untaxed (public, parks, schools)"}
CLASS = {"industrial": "industrial", "other": "other", "houses": "houses", "condos": "multi", "apartments": "multi", "commercial": "commercial", "farm": "other", "exempt": "public"}


def get(url: str, name: str) -> pd.DataFrame | gpd.GeoDataFrame:
    f = DIR / name
    if not f.exists():
        DIR.mkdir(parents=True, exist_ok=True)
        r = requests.get(url, timeout=1800)
        r.raise_for_status()
        f.write_bytes(r.content)
    return gpd.read_file(f) if name.endswith(".geojson") else pd.read_csv(f, dtype=str, low_memory=False)


def budget() -> dict[str, float]:
    r = requests.get(BUDGET, timeout=300, params={"$select": "branch, program, sum(budget) as b", "$group": "branch, program", "$limit": 5000,
                                                  "$where": "budget_year='2026' AND fund_type='Tax Supported'"})
    r.raise_for_status()
    b = pd.DataFrame(r.json())
    b["b"] = pd.to_numeric(b["b"]).fillna(0)
    parks = b["program"].str.contains("Parks and Urban Forestry|River Valley Parks", case=False, na=False)
    roads = b["branch"].isin(["Parks and Roads Services", "Neighbourhood Renewal"]) & ~parks
    every = parks | b["branch"].isin(["Sport and Recreation", "Capital Project Financing"])
    out = {"total": float(b["b"].sum()), "streets": float(b.loc[roads, "b"].sum()), "every_lot": float(b.loc[every, "b"].sum())}
    out["taxed_lot"] = out["total"] - out["streets"] - out["every_lot"]
    return out


def zone_words(d: str) -> str:
    """Edmonton's zone names in the words classify() reads (Public Utility, parks and natural areas, Urban Facilities,
    Alternative Jurisdiction, industrial and commercial zones)."""
    d = str(d)
    return {"Public Utility": "public utility", "Parks and Services": "park", "Neighbourhood Parks and Services": "park", "River Valley": "park river valley",
            "Natural Areas": "park nature", "Urban Facilities": "institution campus hospital", "Alternative Jurisdiction": "government federal provincial",
            "Heavy Industrial": "heavy industry", "Business Employment": "light industrial business", "General Commercial": "retail",
            "Neighbourhood Commercial": "retail", "Business Commercial": "retail", "Agriculture Zone": "farm"}.get(d, d)


def lots() -> gpd.GeoDataFrame:
    a = get(ASSESS, "assessments_2026.csv")
    a.columns = [c.strip().lower().replace(" ", "_") for c in a.columns]
    num = lambda c: pd.to_numeric(a[c].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce").fillna(0)  # noqa: E731
    a["value"] = num("assessed_value")
    # an account split across classes pays each class's rate on its share
    tax = pd.Series(0.0, index=a.index)
    for i in (1, 2, 3):
        cls, pct = a.get(f"mill_class_{i}"), num(f"tax_class_pct_{i}") if f"tax_class_pct_{i}" in a else 0
        if cls is not None:
            tax += a["value"] * pct / 100 * cls.map(RATE).fillna(0)
    single = tax <= 0
    tax[single] = a.loc[single, "value"] * a.loc[single, "tax_class"].map(RATE).fillna(0)
    a["tax"] = tax
    a["kind"] = a["tax_class"].map({"Residential": "res", "Other Residential": "apartments", "Non Residential": "commercial", "Farmland": "farm",
                                     "Mature Area Derelict Residential": "res"}).fillna("res")
    a["suite"] = a["suite"].notna() & a["suite"].astype(str).str.strip().ne("")
    a = a[pd.to_numeric(a["latitude"], errors="coerce").notna()]
    pts = gpd.GeoDataFrame(a, geometry=gpd.points_from_xy(pd.to_numeric(a["longitude"]), pd.to_numeric(a["latitude"])), crs=4326).to_crs(CRS)
    pc = get(PARCELS, "assessment_parcels.csv")
    pc.columns = [c.strip().lower().replace(" ", "_") for c in pc.columns]
    pc = pc[pd.to_numeric(pc["latitude"], errors="coerce").notna()]
    parcels = gpd.GeoDataFrame(pc[["id", "area"]].assign(area=pd.to_numeric(pc["area"], errors="coerce").fillna(0)),
                               geometry=gpd.points_from_xy(pd.to_numeric(pc["longitude"]), pd.to_numeric(pc["latitude"])), crs=4326).to_crs(CRS)
    hit = gpd.sjoin_nearest(pts[["value", "tax", "kind", "suite", "geometry"]], parcels[["id", "geometry"]], how="left", max_distance=300)
    hit = hit[~hit.index.duplicated()]
    placed = hit["id"].notna()
    print(f"Edmonton: {len(a):,} accounts, {placed.mean() * 100:.1f}% joined to {hit['id'].nunique():,} of {len(parcels):,} parcels "
          f"({hit.loc[placed, 'tax'].sum() / hit['tax'].sum() * 100:.1f}% of the tax)")
    by = hit[placed].groupby("id").agg(value=("value", "sum"), tax=("tax", "sum"), n=("value", "size"), suites=("suite", "sum"),
                                       com=("kind", lambda k: (k == "commercial").sum()), apt=("kind", lambda k: (k == "apartments").sum()),
                                       farm=("kind", lambda k: (k == "farm").all()))
    p = parcels.set_index("id").join(by, how="left").reset_index()
    p[["value", "tax"]] = p[["value", "tax"]].fillna(0)
    p["group"] = np.select([p["n"].isna(), p["farm"].eq(True), p["com"] > 0, p["apt"] > 0, (p["n"] > 1) | (p["suites"] > 0)],
                           ["exempt", "farm", "commercial", "apartments", "condos"], "houses")
    # the zone at each parcel's point (Zoning Bylaw 20001, open data fixa-tstc), in words for classify(): the assessment roll
    # gives only a tax class
    zf = DIR / "zoning.geojson"
    if zf.exists():
        zz = gpd.read_file(zf)[["description", "geometry"]].to_crs(CRS)
        hit_z = gpd.sjoin(p[["geometry"]], zz, how="left", predicate="within")
        hit_z = hit_z[~hit_z.index.duplicated()]
        zone = hit_z["description"].reindex(p.index).fillna("")
        p["desc"] = zone.map(zone_words)
        # the roll's non-residential class covers shops, offices and plants alike: land in an industrial zone is industrial
        ind = zone.str.contains("Industrial|Business Employment|Energy and Technology Park", regex=True)
        p.loc[p["group"].eq("commercial") & ind, "group"] = "industrial"
    else:
        p["desc"] = ""
    side = np.sqrt(p["area"].clip(lower=50, upper=400 * 400))  # each parcel as a square of its area, 50 m² to 16 ha
    px, py = p.geometry.x.to_numpy(), p.geometry.y.to_numpy()
    p["geometry"] = [pt.buffer(s / 2, cap_style="square") for pt, s in zip(p.geometry, side)]
    p = gpd.GeoDataFrame(p, geometry="geometry", crs=CRS)
    # the squares only approximate the parcels, so the City's surveyed outlines win where they meet: squares are clipped
    # back from the parks and the river (a square lying wholly inside a park is a real parcel there and stays whole);
    # the parks, less the water, are then untaxed lots, and the river is left a gap like the other cities' rivers
    import shapely
    parks = get(PARKS, "parks.geojson").to_crs(CRS).geometry.make_valid()
    water = get(WATER, "water.geojson").to_crs(CRS).geometry.make_valid()
    # a parcel larger than 16 ha (farmland, mostly) keeps its square and takes the rest of its land from the free hectares
    # nearest its point: the City's land, less its parks and the river
    limits = get(BOUNDARY, "boundary.geojson").to_crs(CRS).geometry.make_valid()
    land = shapely.union_all(limits.values).difference(shapely.union_all(pd.concat([parks, water]).values))
    filled, fill = fill_land(p.geometry.to_numpy(), px, py, p["area"].to_numpy(dtype=float), land, cap=400 * 400)
    p["geometry"] = filled
    print(f"Edmonton: {fill['units']:,} parcels over 16 ha took {fill['placed_ha']:,.0f} of the {fill['wanted_ha']:,.0f} ha their squares left out")
    keep = gpd.GeoDataFrame(geometry=pd.concat([parks, water], ignore_index=True), crs=CRS)
    tree = shapely.STRtree(keep.geometry.values)
    sq, kp = tree.query(p.geometry.values, predicate="intersects")
    clipped = 0
    for i_sq in np.unique(sq):
        g0 = p.geometry.iat[i_sq]
        g1 = g0.difference(shapely.union_all(keep.geometry.values[kp[sq == i_sq]]))
        if g1.area > 0.05 * g0.area:
            p.loc[p.index[i_sq], "geometry"] = g1
            clipped += 1
    park_land = shapely.union_all(parks.values).difference(shapely.union_all(water.values))
    open_land = park_land.difference(p.geometry.union_all())
    extra = gpd.GeoDataFrame(geometry=gpd.GeoSeries([open_land], crs=CRS).explode(index_parts=False), crs=CRS)
    extra = extra[extra.geometry.area > 500].reset_index(drop=True)
    extra = extra.assign(id=[f"park{i}" for i in range(len(extra))], area=extra.geometry.area, value=0.0, tax=0.0, group="exempt")
    print(f"  {clipped:,} parcel squares clipped back from parks and water; {extra.geometry.area.sum() / 1e4:,.0f} ha of parks added as untaxed land")
    p = gpd.GeoDataFrame(pd.concat([p, extra], ignore_index=True), geometry="geometry", crs=CRS)
    p["tax"] = p["tax"] * CITY_TAX / p["tax"].sum()
    p["land"] = 0.0  # the roll gives no land value
    p["built"] = p["group"].ne("exempt")
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & p["built"]
    return p


def streets() -> gpd.GeoSeries:
    r = get(ROADS, "road_network.geojson").to_crs(CRS)
    road = ~r["centerline_type"].astype(str).str.contains("Rail", case=False, na=False)
    city = ~r["responsible_party_description"].astype(str).str.contains("Province|Alberta Transportation|Railway|Rail", case=False, na=False)
    return r[road & city].geometry


def build() -> None:
    p = lots()
    b = budget()
    p["homes"] = census_homes(p, statcan_das("48", CRS))  # 2021 census dwellings by dissemination area (common.census_homes)
    cost, info = spread(p, streets(), {k: b[k] for k in ("streets", "every_lot", "taxed_lot")})
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=False)  # homes are spread from census areas: no density split
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "Edmonton", "country": "Canada", "centre": [53.546, -113.49], "year": 2026, "currency": "CAD", "heights": False}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": {**info, **b}, "cost_to_tax": k, "left_out": 0.0,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"Edmonton: tax ${summary['tax_total'] / 1e6:,.0f}M on {len(p):,} lots; 2026 tax-supported budget ${b['total'] / 1e6:,.0f}M "
          f"(streets ${b['streets'] / 1e6:,.0f}M, every lot ${b['every_lot'] / 1e6:,.0f}M); streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed; "
          f"cost to tax {k:.3f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: {r['lot_ha']:,.0f} ha, tax ${r['tax'] / 1e6:,.1f}M, ratio {r['ratio'] or 0:.2f}")


if __name__ == "__main__":
    build()
