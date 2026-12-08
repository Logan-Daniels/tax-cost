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

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json

D = RAW / "copenhagen"
CRS = 25832
TOTALS = {"land_tax": 3_799.4e6, "business_levy": 1_186.8e6, "public_levy": 291.7e6}  # DKK, the 2026 budget proposal
# functions (main.sub) to the study's rules; everything else under 0, 2, 4, 5 and 6 goes over taxed buildings
STREETS = ("2.", "0.52")
EVERY = ("0.28", "0.32", "0.35", "3.32", "3.35", "3.38")
LEFT_OUT = ("1.", "3.22", "3.30", "3.44", "3.45", "3.46", "5.25", "5.46", "5.48", "5.50", "5.52", "5.54", "5.57", "5.58",
            "5.60", "5.61", "5.62", "5.63", "5.64", "5.65", "5.66", "5.77", "5.80", "5.81", "5.82", "7.", "8.")


def bbr_words(code) -> str:
    """The building register's use codes (BBR anvendelse) in the words classify() reads."""
    c = str(code or "")[:3]
    m = {"221": "light manufacturing", "222": "light manufacturing", "223": "workshop", "229": "", "311": "rail bus transport", "312": "airport",
         "313": "parking", "314": "parking", "315": "port harbour", "319": "transportation", "321": "office", "322": "retail store", "323": "warehouse storage",
         "324": "shopping center", "325": "gas station", "331": "hotel", "332": "hotel", "333": "restaurant", "334": "service", "411": "theatre", "412": "museum",
         "413": "library", "414": "church", "415": "community institution", "416": "amusement", "421": "school", "422": "university", "429": "school education",
         "431": "hospital", "432": "hospital", "433": "health clinic", "441": "day care institution", "442": "nursing institution", "443": "military government",
         "444": "prison government", "490": "institution"}
    if c[:2] == "23":
        return "utility"
    if c[:2] == "53":
        return "sports recreation"
    return m.get(c, "")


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


def homes_and_floor() -> pd.DataFrame:
    """Per property (BFE): homes (built units whose use is residential, 110-199), floor area (built units' areas, fuller
    than the buildings' own totals, which 40% of buildings lack), storeys (the tallest building) and the main use (the
    building with the most floor area). Units reach properties through their building's parcel."""
    par = pd.read_csv(D / "parcels.csv", dtype=str).drop_duplicates("id_lokalId", keep="last").set_index("id_lokalId")["samletFastEjendomLokalId"]
    b = gpd.read_file(D / "buildings.gpkg")
    b = b[b["status"] == "6"].copy()
    b["bfe"] = b["jordstykke"].map(par)
    u = pd.read_csv(D / "units.csv", dtype=str)
    u = u[u["status"] == "6"].copy()
    u["use"] = pd.to_numeric(u["enh020EnhedensAnvendelse"], errors="coerce")
    u["area"] = pd.to_numeric(u["enh026EnhedensSamledeAreal"], errors="coerce").fillna(0)
    u["bfe"] = u["bygning"].map(b.set_index("id_lokalId")["bfe"])
    out = pd.DataFrame({"homes": u[u["use"].between(110, 199)].groupby("bfe").size(), "floor": u.groupby("bfe")["area"].sum()})
    # each property's floor space by use, from its units' use codes and areas (common.FLOOR_USES): homes 110-199, offices 321,
    # shops and services 322, 324, 333, 334, 339, hotels 331-332, industry and storage 210-299 and 323, parking 313-314
    code = u["use"].fillna(0).astype(int)
    cat = np.select([code.between(110, 199), code.eq(321), code.isin([322, 324, 333, 334, 339]), code.isin([331, 332]), code.between(210, 299) | code.eq(323),
                     code.isin([313, 314])], ["f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par"], "f_oth")
    fl = pd.DataFrame({"bfe": u["bfe"], "cat": cat, "area": u["area"]}).pivot_table(index="bfe", columns="cat", values="area", aggfunc="sum", fill_value=0)
    out = out.join(fl, how="left")
    b["floor_b"] = pd.to_numeric(b["byg038SamletBygningsareal"], errors="coerce").fillna(0)
    b["storeys"] = pd.to_numeric(b["byg054AntalEtager"], errors="coerce")
    main = b.sort_values("floor_b").drop_duplicates("bfe", keep="last").set_index("bfe")
    out = out.join(b.groupby("bfe")["storeys"].max(), how="outer").join(pd.to_numeric(main["byg021BygningensAnvendelse"], errors="coerce").rename("bbr_use"), how="outer")
    return out.fillna({"homes": 0, "floor": 0, **{k: 0.0 for k in ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth")}})


def streets(shape) -> gpd.GeoSeries:
    """OpenStreetMap's streets inside the municipality (the properties, 30 m out): its own streets, not the state's motorways."""
    box = gpd.GeoSeries([shape.envelope], crs=CRS).to_crs(4326)
    r = gpd.read_file(f"zip://{D / 'denmark-osm.shp.zip'}!gis_osm_roads_free_1.shp", columns=["fclass"], mask=box).to_crs(CRS)
    r = r[r["fclass"].isin(["primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "service"])]
    return gpd.clip(r, shape).geometry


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
    # the levies: business properties (type E) pay the business levy on their levy base on top of the land tax; public
    # ones (the other types: state, region, municipality) pay the public levy instead of the land tax
    typ = own["daekningsafgiftPligtTypeKode"].fillna("").astype(str).str.strip().values
    out["business"] = typ == "E"
    out["public"] = (typ != "") & (typ != "E")
    raw_land = np.where(out["public"], 0.0, 0.8 * out["g"] * 0.0051)
    raw_business = np.where(out["business"], 0.8 * out["f"] * 0.0127, 0.0)
    raw_public = np.where(out["public"], out["g"] + out["f"], 0.0)
    k = {"land_tax": TOTALS["land_tax"] / raw_land.sum(), "business_levy": TOTALS["business_levy"] / max(raw_business.sum(), 1),
         "public_levy": TOTALS["public_levy"] / max(raw_public.sum(), 1)}
    out["tax"] = raw_land * k["land_tax"] + raw_business * k["business_levy"] + raw_public * k["public_levy"]
    print(f"  land tax computed DKK {raw_land.sum() / 1e6:,.0f}M (x{k['land_tax']:.2f}); business levy DKK {raw_business.sum() / 1e6:,.0f}M on "
          f"{int(out['business'].sum()):,} properties (x{k['business_levy']:.2f}); public levy over {int(out['public'].sum()):,} properties", flush=True)
    # kinds of land: the valuation's use, then the building register's main use where the valuation leaves it open
    hf = homes_and_floor()
    out = out.join(hf, on="bfe")
    out[["homes", "floor"]] = out[["homes", "floor"]].fillna(0)
    use = own["benyttelseKode"].fillna("").astype(str).str.strip().str.zfill(2).values
    unit_use = u.assign(b=u["benyttelseKode"].fillna("").astype(str).str.zfill(2)).groupby("samletFastEjendomLokalId")["b"].agg(lambda x: x.mode().iat[0] if len(x) else "")
    uu_use = unit_use.reindex(out["bfe"].astype(str)).fillna("").values
    bbr = [kind_from_bbr(v) for v in out["bbr_use"].values]
    def kind(i: int) -> str:
        if out["public"].iat[i] or (out["tax"].iat[i] <= 0):
            return "public"
        if out["n_units"].iat[i] > 0:
            return "houses" if uu_use[i] in ("26", "27") else "commercial" if uu_use[i] in ("22", "23") else "industrial" if uu_use[i] == "24" else "flats"
        c = use[i]
        if c in ("01", "41"):
            return bbr[i] if bbr[i] in ("houses", "flats") else ("flats" if out["homes"].iat[i] > 2 else "houses")
        if c in ("02", "03", "22", "23", "33", "34", "42"):
            return "commercial"
        if c in ("04", "24"):
            return "industrial"
        if c in ("08",):
            return "houses"
        if c in ("31", "20", "21", "25"):
            return "flats"
        if c == "09":
            return "vacant"
        return bbr[i] or "other"
    out["group"] = [kind(i) for i in range(len(out))]
    out["desc"] = [bbr_words(v) for v in out["bbr_use"].values]
    out["value"], out["land"] = out["g"], out["g"]
    out["taxed"] = out["tax"] > 0
    out["served"] = out["taxed"] & (out["floor"] > 0)
    shape = shapely.union_all(out.geometry.values).buffer(30)
    rules, left = budget()
    cost, info = spread(out, streets(shape), rules)
    kc = out["tax"].sum() / cost.sum()
    out["cost"] = cost * kc
    out["net"] = out["tax"] - out["cost"]
    out["cls"] = out["group"].map(CLASS).fillna("other")
    out = classify(out, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
    out.loc[out["cls"].eq("multi") & (out["storeys"] >= 5), "cls"] = "tower"
    g = grid(out, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": "copenhagen", "name": "Copenhagen", "country": "Denmark", "centre": [55.6761, 12.5683], "year": 2026, "currency": "DKK",
            "heights": True, "tax_word": "land tax and property levies"}
    write_grid(g, CRS, WEB / "copenhagen" / "grid.geojson", meta)
    groups = groups_table(out, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(out["tax"].sum()), "budget": {**info, "rules": rules, "left_out_by_function": left},
               "cost_to_tax": float(kc), "left_out": float(sum(left.values())), "lot_ha": float(out.geometry.area.sum() / 1e4),
               "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()), "cells_deficit": int((g.net < 0).sum()),
               "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()), "groups": groups,
               "taxes": {"totals_2026": TOTALS, "scale": k, "valuation_years": own["aar"].value_counts().sort_index().tail(4).to_dict()}}
    write_json(WEB / "copenhagen" / "summary.json", summary, pretty=True)
    print(f"Copenhagen: tax DKK {out['tax'].sum() / 1e6:,.0f}M; spending DKK {sum(rules.values()) / 1e6:,.0f}M spread ({info.get('placed_pct', 0):.0f}% of street points placed), "
          f"costs scaled x{kc:.3f}; homes {out['homes'].sum():,.0f}; {len(g):,} squares, {summary['cells_surplus']:,} above zero", flush=True)
    for r in groups:
        print(f"  {r['label']}: tax DKK {r['tax_ha']:,.0f}/ha, cost DKK {r['cost_ha']:,.0f}/ha on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
    raise SystemExit
    r, o = budget()
    print({k: f"DKK {v / 1e6:,.0f}M" for k, v in r.items()}, f"| left out DKK {sum(o.values()) / 1e6:,.0f}M:",
          {k: round(v / 1e6) for k, v in sorted(o.items(), key=lambda kv: -kv[1])[:8]})
