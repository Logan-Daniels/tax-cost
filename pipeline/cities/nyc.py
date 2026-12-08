"""New York City: every tax lot in MapPLUTO (NYC Planning, with the Department of Finance's assessed and exempt values),
taxed at its class's FY2026 rate and scaled to each class's FY2026 levy (DOF's Annual Report, Table 19), against the
City's FY2027 adopted expense budget by agency (NYC Open Data, Expense Budget), spread as in DECISIONS.md.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.nyc_fetch   # once, about an hour
    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.nyc
"""
from __future__ import annotations

import glob

import geopandas as gpd
import numpy as np
import pandas as pd

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "nyc", 32618  # WGS 84 / UTM zone 18N
DIR = RAW / "nyc"
RATE = {1: 0.19843, 2: 0.12439, 3: 0.11108, 4: 0.10848}  # FY2026 final rates, on assessed value
LEVY = {1: 5_430.3e6, 2: 14_869.4e6, 4: 14_532.0e6}  # FY2026 class levies; class 3 is mostly utility equipment and franchises off the lots
# FY2027 adopted expense budget (NYC Open Data mwzb-yiwb, publication of 30 June 2026), $ millions, by agency: $117,791
# million in all. The tax stays on the FY2026 final rates and levies: the Council hasn't adopted final FY2027 rates (a
# law signed 25 September 2026 lets it choose a lower class-share cap until 1 December), and Finance bills FY2027 at the
# FY2026 rates meanwhile. (FY2026: $114,385 million; Education 32,682, CUNY 1,369, DEP 1,677, DOT 1,449, Sanitation
# 1,947, Parks 618, Debt Service 3,672.)
TOTAL, LEFT_OUT = 117_791, 34_997 + 1_554 + 1_752  # schools (Education, CUNY) and water and sewers (Environmental Protection, paid by water rates)
STREETS = 1_503 + 1_988  # Transportation and Sanitation (collection and street cleaning) along the streets
EVERY_LOT = 688 + 4_874  # Parks and Recreation and Debt Service over all lots
USE = {"01": "houses", "02": "walkups", "03": "elevator", "04": "mixed", "05": "commercial", "06": "industrial", "07": "transport",
       "08": "institutions", "09": "open", "10": "parking", "11": "vacant"}
CLASS = {"houses": "houses", "walkups": "multi", "elevator": "multi", "mixed": "commercial", "commercial": "commercial",
         "industrial": "industrial", "transport": "other", "institutions": "other", "open": "public", "parking": "commercial",
         "vacant": "vacant", "exempt": "public", "other": "other"}
LABELS = {"houses": "One- and two-family houses", "walkups": "Walk-up apartment buildings", "elevator": "Elevator apartment buildings",
          "mixed": "Mixed residential and commercial", "commercial": "Commercial and offices", "industrial": "Industrial and manufacturing",
          "transport": "Transport and utility", "institutions": "Taxable public facilities and institutions", "open": "Open space",
          "parking": "Parking", "vacant": "Vacant land", "exempt": "Exempt (public, institutional, nonprofit)", "other": "Other"}


def bldg_words(b: str) -> str:
    """PLUTO's building class in the words classify() reads (the Department of Finance's building class codes)."""
    b = str(b).upper().strip()
    c, d = b[:1], b[:2]
    special = {"G6": "parking", "G7": "parking", "Z2": "parking", "G1": "parking garage", "G2": "parking garage", "G0": "parking garage",
               "G3": "gas station", "G4": "gas station", "G8": "auto dealer", "F1": "heavy industry", "F8": "heavy industry tank farm",
               "F5": "light manufacturing", "F2": "light manufacturing", "F4": "light manufacturing", "F9": "light manufacturing",
               "Q1": "park", "Q5": "golf", "Q6": "stadium", "Z8": "cemetery", "T1": "airport", "T2": "port pier", "Y7": "port terminal",
               "Y1": "fire station government", "Y2": "police government", "Y3": "prison government", "Y4": "military government", "Z1": "court government",
               "Z3": "post office", "W5": "college university", "W6": "college university", "I1": "hospital", "I5": "hospital", "M1": "church", "M2": "church",
               "M3": "church", "M4": "church", "M9": "church"}
    if d in special:
        return special[d]
    return {"O": "office", "K": "retail store", "H": "hotel", "E": "warehouse", "L": "light manufacturing loft", "J": "theatre",
            "I": "hospital health", "M": "church religious", "N": "institution nursing", "P": "museum culture", "Q": "park recreation",
            "T": "transportation", "U": "utility", "W": "school education", "Y": "government", "Z": ""}.get(c, "")


def tax_class(bc: pd.Series) -> pd.Series:
    """Tax class from the building class: 1 for one- to three-family homes and small mixed buildings and residential
    vacant land, 3 for utilities, 2 for other residential, 4 for everything else."""
    b = bc.fillna("").astype(str)
    one = b.str.match(r"^(A|B)") | b.isin(["C0", "S0", "S1", "S2", "V0", "R3", "R6", "G0"])
    three = b.str.match(r"^U")
    two = ~one & b.str.match(r"^(C|D|R|S)")
    return pd.Series(4, index=b.index).mask(two, 2).mask(three, 3).mask(one, 1)


def lots() -> tuple[gpd.GeoDataFrame, dict]:
    p = pd.concat([gpd.read_parquet(f) for f in sorted(glob.glob(str(DIR / "pluto" / "part_*.parquet")))], ignore_index=True)
    p = gpd.GeoDataFrame(p, geometry="geometry", crs=4326).to_crs(CRS)
    for c in ("AssessTot", "ExemptTot", "AssessLand", "BldgArea", "UnitsRes"):
        p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0)
    p["cls_tax"] = tax_class(p["BldgClass"])
    p["taxable"] = (p["AssessTot"] - p["ExemptTot"]).clip(lower=0)
    p["tax"] = p["taxable"] * p["cls_tax"].map(RATE)
    scale = {k: LEVY[k] / p.loc[p["cls_tax"] == k, "tax"].sum() for k in LEVY}
    p["tax"] *= p["cls_tax"].map(scale).fillna(1.0)
    # values: assessed values are 6% (class 1) or 45% of market value
    p["value"] = p["AssessTot"] / p["cls_tax"].map({1: 0.06, 2: 0.45, 3: 0.45, 4: 0.45})
    p["land"] = p["AssessLand"] / p["cls_tax"].map({1: 0.06, 2: 0.45, 3: 0.45, 4: 0.45})
    p["group"] = p["LandUse"].astype(str).str.zfill(2).map(USE).fillna("other")
    p["desc"] = p["BldgClass"].fillna("").astype(str).map(bldg_words) + " | " + p["BldgClass"].fillna("").astype(str)
    p.loc[p["tax"] <= 0, "group"] = "exempt"
    p["geometry"] = p.geometry.make_valid().buffer(0)
    p = p[p.geometry.area > 0].reset_index(drop=True)
    p["taxed"] = p["tax"] > 0
    p["served"] = p["taxed"] & (p["BldgArea"] > 0) & (p["group"] != "vacant")
    p["homes"] = p["UnitsRes"]  # PLUTO's residential units
    # floor space by use (common.FLOOR_USES) from PLUTO's areas: residential, office, retail, garage, storage and factory, other
    # (hotels have no area of their own in PLUTO: a hotel building's other area is its hotel space)
    for c in ("ResArea", "OfficeArea", "RetailArea", "GarageArea", "StrgeArea", "FactryArea", "OtherArea"):
        p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0.0) if c in p else 0.0
    hotel = p["BldgClass"].astype(str).str.startswith("H")
    p["f_res"], p["f_off"], p["f_ret"], p["f_par"] = p["ResArea"], p["OfficeArea"], p["RetailArea"], p["GarageArea"]
    p["f_ind"] = p["StrgeArea"] + p["FactryArea"]
    p["f_hot"] = np.where(hotel, p["OtherArea"], 0.0)
    p["f_oth"] = np.where(hotel, 0.0, p["OtherArea"])
    p["floor"] = p["BldgArea"] * 0.092903  # PLUTO's gross building floor area, square feet to m²
    return p, {"lots": int(len(p)), "scale": {str(k): float(v) for k, v in scale.items()}}


def build() -> None:
    p, roll = lots()
    streets = gpd.read_file(DIR / "centerline.geojson").to_crs(CRS)
    streets = streets[streets["rw_type"].astype(str).isin(["1", "10"])]  # streets and alleys; highways, ramps, paths and ferries out
    spend = {"streets": STREETS * 1e6, "every_lot": EVERY_LOT * 1e6, "taxed_lot": (TOTAL - LEFT_OUT - STREETS - EVERY_LOT) * 1e6}
    cost, info = spread(p, streets.geometry, spend)
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="transport", homes_by_lot=True)  # subgroups; transport and utilities to the transport group
    p.loc[p["group"].eq("elevator"), "cls"] = "tower"  # the map's mid- and high-rise apartments: PLUTO's elevator buildings
    g = grid(p, ["tax", "cost", "net", "value", "land"])
    meta = {"slug": SLUG, "name": "New York City", "country": "United States", "centre": [40.7128, -74.0060], "year": 2026, "currency": "USD", "heights": True}
    write_grid(g, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": info, "cost_to_tax": k, "left_out": LEFT_OUT * 1e6,
               "left_out_note": "Education, CUNY and Environmental Protection", "roll": roll,
               "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(g)), "cells_surplus": int((g.net > 0).sum()),
               "cells_deficit": int((g.net < 0).sum()), "surplus_total": float(g.net[g.net > 0].sum()), "median_net": float(g.net.median()),
               "groups": groups}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"New York City: {len(p):,} lots, tax ${p['tax'].sum() / 1e6:,.0f}M (class scales {roll['scale']}); budget spread "
          f"${info['total'] / 1e6:,.0f}M (streets {info['street_km']:,.0f} km, {info['placed_pct']:.1f}% placed); cost to tax {k:.3f}; "
          f"{len(g):,} squares, {summary['cells_surplus']:,} above zero")
    for r in groups:
        print(f"  {r['label']}: tax ${r['tax_ha']:,.0f}/ha, cost ${r['cost_ha']:,.0f}/ha, balance ${r['net_ha']:,.0f}/ha, "
              f"${r['net'] / 1e6:,.1f}M on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
