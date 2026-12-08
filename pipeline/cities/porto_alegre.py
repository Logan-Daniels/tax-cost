"""Porto Alegre: the IPTU actually charged in 2026 on every unit (the City's open data, iptu_2026.csv, CC BY), placed
by its address on the City's street axes (SMAMUS EixosLogradouros: each segment's odd and even number ranges), one
point per lot (setor, quarteirão, lote), drawn as a square of its land area with the land fill for large lots (the
city's neighbourhoods, which leave out the Guaíba). Costs: the 2025 municipal accounts by function (Tesouro Nacional,
SICONFI, DCA Anexo I-E, liquidated spending): education, pensions and sanitation (DMAE, funded by its tariffs) left
out. Streets: the same axes. The waste fee billed with the IPTU (TCL) isn't counted as tax.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.porto_alegre
"""
from __future__ import annotations

import json
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from ..common import classify, RAW, WEB, fill_land, grid, groups_table, spread, write_grid, write_json

D = RAW / "porto-alegre"
CRS = 31982  # SIRGAS 2000 / UTM zone 22S
CAP = 400 * 400
LABELS = {"other": "Transport, utilities and other", "houses": "Mostly houses", "flats": "Mostly apartment buildings", "commercial": "Mostly shops, offices and other businesses",
          "vacant": "Vacant land", "farm": "Farmland", "exempt": "Land that pays no IPTU (public, immune or exempt)"}
CLASS = {"other": "other", "houses": "houses", "flats": "multi", "commercial": "commercial", "vacant": "other", "farm": "other", "exempt": "public"}
STREETS, EVERY, LEFT_OUT = ("15", "26", "18"), ("13", "27", "28"), ("12", "09", "17")  # by function: see budget()


def units() -> pd.DataFrame:
    u = pd.read_csv(D / "iptu_2026.csv", sep=";", dtype=str, on_bad_lines="skip", encoding_errors="replace")
    u = u[u["ano_exercicio"].astype(str).str.strip().eq("2026")].copy()
    for c in ("mtr_area_real", "mtr_area_construida_total", "vlr_venal_terreno", "vlr_venal_imovel", "vlr_imposto"):
        u[c] = pd.to_numeric(u[c].astype(str).str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce").fillna(0)
    u["num"] = pd.to_numeric(u["num_endloc_endereco"], errors="coerce")
    u["code"] = pd.to_numeric(u["cod_endloc_logradouro"], errors="coerce")
    u["lot"] = u["num_setor"].astype(str).str.strip() + "-" + u["num_quarteirao"].astype(str).str.strip() + "-" + u["num_lote"].astype(str).str.strip()
    return u


def axes() -> gpd.GeoDataFrame:
    e = gpd.read_file(f"zip://{D / 'Shapefile_Logradouros.zip'}!EixosLogradouros.shp").to_crs(CRS)
    e = e[e.geometry.notna() & ~e.geometry.is_empty].reset_index(drop=True)  # a few segments come without a line
    for c in ("NRIMPINI", "NRIMPFIN", "NRPARINI", "NRPARFIN"):
        e[c] = pd.to_numeric(e[c], errors="coerce")
    return e


def geocode(codes: np.ndarray, nums: np.ndarray, e: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Each address's point: the segment of its street whose range on the address's side (odd or even) holds the
    number, at the number's place along it; else the nearest range on the street. Returns x, y, the side's unit normal
    (odd numbers to one side of the segment, even to the other) and how many matched."""
    xs, ys, hit = np.full(len(codes), np.nan), np.full(len(codes), np.nan), 0
    nx, ny = np.zeros(len(codes)), np.zeros(len(codes))
    by = {int(k): (g.geometry.values, g["NRIMPINI"].values, g["NRIMPFIN"].values, g["NRPARINI"].values, g["NRPARFIN"].values) for k, g in e.groupby("CDLOG")}
    for i, (code, num) in enumerate(zip(codes, nums)):
        if not np.isfinite(code) or int(code) not in by or not np.isfinite(num):
            continue
        geo, lo_o, hi_o, lo_e, hi_e = by[int(code)]
        lo, hi = (lo_o, hi_o) if int(num) % 2 == 1 else (lo_e, hi_e)
        k = np.where((lo <= num) & (num <= hi))[0]
        if len(k):
            j, hit = k[0], hit + 1
            t = (num - lo[j]) / (hi[j] - lo[j]) if hi[j] > lo[j] else 0.5
        else:
            d = np.fmin(np.abs(lo - num), np.abs(hi - num))
            if not np.isfinite(d).any():
                continue
            j = int(np.nanargmin(d))
            t = 0.0 if abs(lo[j] - num) <= abs(hi[j] - num) else 1.0
        t = float(np.clip(t, 0, 1))
        p = geo[j].interpolate(t, normalized=True)
        a, b = geo[j].interpolate(max(t - 0.02, 0), normalized=True), geo[j].interpolate(min(t + 0.02, 1), normalized=True)
        dx, dy = b.x - a.x, b.y - a.y
        n = (dx * dx + dy * dy) ** 0.5 or 1.0
        side = 1.0 if int(num) % 2 == 1 else -1.0
        xs[i], ys[i], nx[i], ny[i] = p.x, p.y, -dy / n * side, dx / n * side
    return xs, ys, nx, ny, hit


def lots(u: pd.DataFrame) -> pd.DataFrame:
    uso, fin, typ = (u[c].fillna("").astype(str).str.strip() for c in ("des_uso", "des_finalidade", "des_endloc_tipo_unidade"))
    u = u.assign(home=(uso.eq("Exclusivamente Residencial") & ~typ.isin(["Box", "Garagem"])).astype(int), apt=fin.eq("APARTAMENTO").astype(int),
                 com=uso.eq("Não Exclusivamente Residencial").astype(int), vac=fin.eq("TERRENO").astype(int), agr=uso.eq("Agrícola").astype(int))
    # each unit's built area by use (common.FLOOR_USES), from its purpose and kind: a tower's flats, salas, lojas and boxes are
    # units of their own
    w = (fin + " " + typ).str.upper()
    has = lambda pat: w.str.contains(pat, regex=True)  # noqa: E731
    cat = np.select([fin.eq("TERRENO"), has("BOX|GARAG|ESTACION"), has("SALA|ESCRIT|CONSULT"), has(r"LOJA|COM[EÉ]RCIO|SERVI[CÇ]|POSTO DE COMBUST|\bLJ\b"), has("HOTEL|MOTEL"), has("DEP[OÓ]S|PAVILH|GALP|IND[UÚ]STR"),
                     has("APARTAMENTO|CASA|RESID") | uso.eq("Exclusivamente Residencial")], ["", "f_par", "f_off", "f_ret", "f_hot", "f_ind", "f_res"], "f_oth")
    built_area = pd.to_numeric(u["mtr_area_construida_total"], errors="coerce").fillna(0.0)
    u = u.assign(**{k: np.where(cat == k, built_area, 0.0) for k in ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth")})
    area = u.groupby("lot")["mtr_area_real"].agg(lambda a: a.iloc[0] if a.nunique() == 1 else a.sum())  # the lot's area, or its units' shares
    g = u.groupby("lot").agg(tax=("vlr_imposto", "sum"), value=("vlr_venal_imovel", "sum"), land=("vlr_venal_terreno", "sum"),
                             floor=("mtr_area_construida_total", "sum"), homes=("home", "sum"), apt=("apt", "sum"), com=("com", "sum"),
                             vac=("vac", "sum"), agr=("agr", "sum"), n=("lot", "size"),
                             **{k: (k, "sum") for k in ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth")})
    g["area"] = area
    # each lot's most valuable unit's purpose and kind, in Portuguese (classify() reads "loja", "escritório", "garagem", "indústria")
    top = u.sort_values("vlr_venal_imovel", ascending=False).drop_duplicates("lot").set_index("lot")
    g["desc"] = (top["des_finalidade"].fillna("").astype(str) + " | " + top["des_uso"].fillna("").astype(str) + " | " + top["des_endloc_tipo_unidade"].fillna("").astype(str)).reindex(g.index).fillna("")
    g = g.join(u.drop_duplicates("lot").set_index("lot")[["code", "num"]])
    # a lot with homes stays a house or flats lot even when its homes pay nothing (exempt by value): only untaxed lots
    # without homes (public, immune and other) are exempt land, as in São Paulo
    g["group"] = np.select([(g["tax"] <= 0) & (g["homes"] <= 0), g["agr"] > 0, g["vac"] == g["n"], g["com"] * 2 > g["n"], (g["apt"] > 0) | (g["homes"] > 2), g["homes"] > 0],
                           ["exempt", "farm", "vacant", "commercial", "flats", "houses"], "commercial")
    return g


def budget() -> tuple[dict, dict]:
    items = json.load(open(D / "dca_2025_anexo_I-E.json"))["items"]
    rows = [r for r in items if r["coluna"] == "Despesas Liquidadas" and re.match(r"^\d{2} - ", r["conta"] or "") and "Intra" not in (r.get("rotulo") or "")]
    by: dict[str, float] = {}
    for r in rows:
        by[r["conta"][:2]] = by.get(r["conta"][:2], 0.0) + float(r["valor"] or 0)
    rules, out = {"streets": 0.0, "every_lot": 0.0, "taxed_lot": 0.0}, {}
    for code, v in by.items():
        if code in LEFT_OUT:
            out[code] = v
        else:
            rules["streets" if code in STREETS else "every_lot" if code in EVERY else "taxed_lot"] += v
    return rules, out


def build() -> None:
    import time
    t0 = time.time()
    stamp = lambda what: print(f"  [{time.time() - t0:6.1f}s] {what}", flush=True)  # noqa: E731
    u = units()
    stamp("units read")
    g = lots(u)
    e = axes()
    stamp("lots and axes")
    xs, ys, nx, ny, hit = geocode(g["code"].values.astype(float), g["num"].values.astype(float), e)
    stamp("geocoded")
    ok = np.isfinite(xs)
    print(f"Porto Alegre: {len(u):,} units on {len(g):,} lots; IPTU R$ {u['vlr_imposto'].sum() / 1e6:,.1f}M; {hit:,} lots matched to a "
          f"segment's range, {int(ok.sum()) - hit:,} to the nearest range on their street, {int((~ok).sum()):,} not placed "
          f"(R$ {g.loc[~ok, 'tax'].sum() / 1e6:,.2f}M)", flush=True)
    g, xs, ys, nx, ny = g[ok].copy(), xs[ok], ys[ok], nx[ok], ny[ok]
    land = gpd.read_file(f"zip://{D / 'Shapefile_Bairros.zip'}").to_crs(CRS)
    land = shapely.union_all(shapely.make_valid(land.geometry.values))
    side = np.sqrt(g["area"].clip(lower=50, upper=CAP).values)
    # beside the street, not on it: odd numbers one side, even the other, half the lot's width plus half a street (6 m) out
    # from the centreline (lots facing each other across a street otherwise share the line and stack: 1,624% at worst)
    xs, ys = xs + nx * (side / 2 + 6), ys + ny * (side / 2 + 6)
    # lots sharing one address (a gated development's houses behind its gate: up to 75 at one number) laid out as a grid
    # behind the street point, columns along the street and rows back into the block, not stacked on one point (grouping
    # by landing point instead also merged lots from opposite sides of a street and made the overlaps worse)
    tx, ty = ny, -nx
    for idx in pd.Series(np.arange(len(g))).groupby([g["code"].values, g["num"].values]).groups.values():
        idx = np.asarray(idx)
        if len(idx) < 2:
            continue
        c, cell = int(np.ceil(np.sqrt(len(idx)))), float(np.median(side[idx]))
        for r, i in enumerate(idx):
            row, col = divmod(r, c)
            xs[i] += tx[i] * (col - (c - 1) / 2) * cell + nx[i] * row * cell
            ys[i] += ty[i] * (col - (c - 1) / 2) * cell + ny[i] * row * cell
    geom = shapely.box(xs - side / 2, ys - side / 2, xs + side / 2, ys + side / 2)
    stamp("land outline")
    geom, fill = fill_land(geom, xs, ys, g["area"].to_numpy(dtype=float), land, cap=CAP)
    stamp("filled")
    p = gpd.GeoDataFrame(g.reset_index(drop=True), geometry=geom, crs=CRS)
    p["taxed"] = (p["tax"] > 0) | (p["homes"] > 0)  # exempt homes are on the roll and served like the rest
    p["served"] = p["taxed"] & (p["floor"] > 0)
    rules, left = budget()
    streets = e.geometry  # the City's own street axes, inside its limits already (clipping to a buffer of the 300,000-vertex outline took minutes)
    stamp("streets clipped")
    cost, info = spread(p, streets, rules)
    stamp("spread")
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
    gr = grid(p, ["tax", "cost", "net", "value", "land"])
    stamp("grid")
    meta = {"slug": "porto-alegre", "name": "Porto Alegre", "country": "Brazil", "centre": [-30.0346, -51.2177], "year": 2026, "currency": "BRL",
            "heights": False, "tax_word": "property tax (IPTU)"}
    write_grid(gr, CRS, WEB / "porto-alegre" / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": {**info, "rules": rules, "left_out_by_function": left}, "cost_to_tax": float(k),
               "left_out": float(sum(left.values())), "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(gr)),
               "cells_surplus": int((gr.net > 0).sum()), "cells_deficit": int((gr.net < 0).sum()), "surplus_total": float(gr.net[gr.net > 0].sum()),
               "median_net": float(gr.net.median()), "groups": groups, "fill": fill, "geocoded": {"lots": int(len(g)), "on_a_range": int(hit)}}
    write_json(WEB / "porto-alegre" / "summary.json", summary, pretty=True)
    print(f"Porto Alegre: spending R$ {sum(rules.values()) / 1e6:,.0f}M spread ({info.get('placed_pct', 0):.0f}% of street points placed), costs scaled x{k:.3f}; "
          f"large lots filled {fill['placed_ha']:,.0f} of {fill['wanted_ha']:,.0f} ha; {len(gr):,} squares, {summary['cells_surplus']:,} above zero", flush=True)
    for r in groups:
        print(f"  {r['label']}: tax R$ {r['tax_ha']:,.0f}/ha, cost R$ {r['cost_ha']:,.0f}/ha on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
