"""São Paulo: every lot's IPTU for 2026, computed unit by unit from the City's fiscal cadastre (TPCL, IPTU_2026.csv:
3,920,972 units) by the 2026 rules and scaled to the IPTU the City collected in 2025 (R$ 18,259.7M, SICONFI DCA 2025
Anexo I-C), against the City's 2025 spending by function, spread as in DECISIONS.md.

Assessed value (valor venal) as the Planta Genérica de Valores builds it (Lei 10.235/1986): land area, times the
unit's ideal fraction, times the land value per m2, with a depth factor (the square root rule: lots deeper than 40 m
and shallower than 10 m lose value) and approximate lot-type factors (corners and double frontages up, interior, rear
and landlocked lots down); plus built area times the construction value per m2 times the obsolescence factor.

IPTU 2026 (Lei 6.989/1966 as set by Lei 15.889/2013 and Lei 18.330/2025): residential built property 1.0% and other
built property and land 1.5%, with the band adjustments applied slice by slice (residential -0.3, -0.1, +0.1, +0.3,
+0.5 points; the rest -0.4, -0.2, 0, +0.2, +0.4, at R$150,000, 300,000, 600,000 and 1,200,000). Built property up
to R$150,000 is exempt, and residences of standards A to C (types 1 and 2) up to R$260,000; above those, the base is
reduced by 450,000 or 780,000 less twice the value, up to R$225,000 and R$390,000. Garages and car parks get neither.
Left out: the one-property-per-taxpayer limit (the open cadastre has no owners), the income-tested exemptions for
retirees, the excess-area rule and the 10% cap on increases; scaling to the revenue absorbs them in total. Temples are
immune and pay nothing; the open cadastre flags no other immunity.

Costs: SICONFI DCA 2025 Anexo I-E, spending liquidated by function: transport, urbanism, environmental management and
sanitation (mostly drainage: Sabesp, the state's company, runs water and sewers) along the streets; culture, sport
and leisure and special charges (debt) over every lot; the rest over taxed lots with buildings; education and
pensions left out.

Lots: GeoSampa's fiscal lots (lote_cidadao, open WFS); units join on sector, block and lot, and condominium units on
their building's lot (lot 0000 with the condominium's number). A lot is on the roll when it has units that aren't all
immune: homes exempt by value stay houses or flats and share the costs of taxed buildings; only lots off the roll
(public land, temples) are exempt land. Streets: CET's road classification (the whole network).

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.sao_paulo
"""
from __future__ import annotations

import json
import re
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from ..common import classify, RAW, WEB, grid, groups_table, spread, write_grid, write_json

SLUG, CRS = "sao-paulo", 31983  # SIRGAS 2000 / UTM zone 23S
D = RAW / SLUG
IPTU_2025 = 18_259.7e6  # 1.1.1.2.50.0.0, gross revenue realised in 2025
STREETS, EVERY, LEFT_OUT = ("15", "26", "18", "17"), ("13", "27", "28"), ("12", "09")
LABELS = {"other": "Transport, utilities and other", "houses": "Mostly houses", "flats": "Mostly apartment buildings", "commercial": "Mostly shops, offices and other businesses",
          "vacant": "Vacant land", "exempt": "Exempt and public land"}
CLASS = {"other": "other", "houses": "houses", "flats": "multi", "commercial": "commercial", "vacant": "other", "exempt": "public"}
LOT_TYPE = {"Normal": 1.0, "De esquina": 1.10, "Lote de esquina em ZER": 1.0, "De duas ou mais frentes": 1.05, "Terreno interno": 0.75,
            "Lote de fundos": 0.70, "Lote encravado": 0.60}
BANDS = np.array([150_000, 300_000, 600_000, 1_200_000])
RES_ADJ = np.array([-0.003, -0.001, 0.001, 0.003, 0.005])
OTHER_ADJ = np.array([-0.004, -0.002, 0.0, 0.002, 0.004])
RESIDENTIAL = {"Apartamento em condomínio", "Residência", "Residência coletiva, exclusive cortiço (mais de uma residência no lote)",
               "Residência e outro uso (predominância residencial)", "Flat residencial em condomínio", "Cortiço",
               "Prédio de apartamento, não em condomínio, de uso exclusivamente residencial",
               "Prédio de apartamento, não em condomínio, de uso misto (apartamentos e escritórios e/ou consultórios), com ou sem loja (predominância residencial)",
               "Garagem (unidade autônoma) em edifício em condomínio de uso exclusivamente residencial", "Depósito Condomínio Residencial"}
COLS = ["NUMERO DO CONTRIBUINTE", "NUMERO DO CONDOMINIO", "FRACAO IDEAL", "AREA DO TERRENO", "AREA CONSTRUIDA", "VALOR DO M2 DO TERRENO",
        "VALOR DO M2 DE CONSTRUCAO", "FATOR DE OBSOLESCENCIA", "TESTADA PARA CALCULO", "TIPO DE TERRENO", "TIPO DE USO DO IMOVEL",
        "TIPO DE PADRAO DA CONSTRUCAO"]


def banded(base: np.ndarray, rate: float, adj: np.ndarray) -> np.ndarray:
    """The base rate on the whole base, plus each band's adjustment on the slice of the base inside it."""
    edges = np.concatenate([[0.0], BANDS, [np.inf]])
    slices = np.clip(base[:, None] - edges[None, :-1], 0, (edges[1:] - edges[:-1])[None, :])
    return base * rate + (slices * adj[None, :]).sum(axis=1)


def units() -> pd.DataFrame:
    with zipfile.ZipFile(D / "IPTU_2026.zip") as z, z.open("IPTU_2026.csv") as f:
        u = pd.read_csv(f, sep=";", usecols=COLS, dtype=str, encoding="utf-8")
    num = lambda c: pd.to_numeric(u[c], errors="coerce").fillna(0.0).to_numpy()  # noqa: E731
    frac, at, ac = num("FRACAO IDEAL"), num("AREA DO TERRENO"), num("AREA CONSTRUIDA")
    vt, vc, ob, front = num("VALOR DO M2 DO TERRENO"), num("VALOR DO M2 DE CONSTRUCAO"), num("FATOR DE OBSOLESCENCIA"), num("TESTADA PARA CALCULO")
    depth = np.where(front > 0, at / np.maximum(front, 1e-9), 25.0)
    fp = np.where(depth > 40, np.sqrt(40 / np.maximum(depth, 40)), np.where(depth < 10, np.sqrt(np.maximum(depth, 1) / 10), 1.0))
    fp = np.clip(fp, 0.5, 1.0)
    ft = u["TIPO DE TERRENO"].map(LOT_TYPE).fillna(1.0).to_numpy()
    land = at * frac * vt * fp * ft
    use = u["TIPO DE USO DO IMOVEL"].fillna("").str.strip()
    std = u["TIPO DE PADRAO DA CONSTRUCAO"].fillna("").str.strip()
    vacant = use.eq("Terreno").to_numpy() | (ac <= 0)
    build = np.where(vacant, 0.0, ac * vc * ob)
    value = land + build
    residential = use.isin(RESIDENTIAL).to_numpy() & ~vacant
    garage = use.str.startswith("Garagem").to_numpy() | std.str.startswith("Edifício de garagens").to_numpy()
    modest = std.str.match(r"^Residencial (horizontal|vertical) - padrão [ABC]$").to_numpy() & residential & ~garage
    base = value.copy()
    built_benefit = ~vacant & ~garage
    # exemptions, then the reduced bases just above them (Lei 18.330/2025)
    base[built_benefit & (value <= 150_000)] = 0.0
    m = modest & (value <= 260_000)
    base[m] = 0.0
    m = modest & (value > 260_000) & (value < 390_000)
    base[m] = (3 * value - 780_000)[m]
    m = built_benefit & ~modest & (value > 150_000) & (value < 225_000)
    base[m] = (3 * value - 450_000)[m]
    tax = np.where(residential, banded(base, 0.010, RES_ADJ), banded(base, 0.015, OTHER_ADJ))
    tax[use.eq("Templo").to_numpy()] = 0.0  # places of worship are immune (Constitution, art. 150, VI, b); the open cadastre flags no other immunity
    sql = u["NUMERO DO CONTRIBUINTE"].str.replace(r"\D", "", regex=True).str.zfill(11)
    condo = u["NUMERO DO CONDOMINIO"].fillna("00-0").str[:2]
    key = np.where(condo.eq("00"), sql.str[:10], sql.str[:6] + "C" + condo)
    homes = np.select([use.isin(["Apartamento em condomínio", "Residência", "Residência e outro uso (predominância residencial)", "Flat residencial em condomínio",
                                 "Loja e residência (predominância comercial)"]),
                       use.eq("Residência coletiva, exclusive cortiço (mais de uma residência no lote)"),
                       use.str.startswith("Prédio de apartamento"), use.eq("Cortiço")],
                      [1.0, 2.0, np.maximum(2.0, np.round(ac / 70)), np.maximum(2.0, np.round(ac / 30))], 0.0)
    return pd.DataFrame({"key": key, "value": value, "land": land, "floor": np.where(vacant, 0.0, ac), "tax": tax, "homes": homes,
                         "apt": use.isin(["Apartamento em condomínio", "Flat residencial em condomínio"]).to_numpy() | use.str.startswith("Prédio de apartamento").to_numpy(),
                         "com": ~residential & ~vacant & ~garage, "vac": vacant, "counted": ~garage, "imm": use.eq("Templo").to_numpy(), "use": use.to_numpy(),
                         **floor_uses(use, np.where(vacant, 0.0, ac))})


def floor_uses(use: pd.Series, area: np.ndarray) -> dict[str, np.ndarray]:
    """Each unit's built area by use (common.FLOOR_USES), from the roll's use type: a tower's flats, offices, shops and
    garages are units of their own, so a lot's mix of floor space adds up from them. Mixed types go to the use the roll
    says predominates; a whole building of apartments and offices is split evenly."""
    u = use.fillna("").str.lower()
    has = lambda *w: u.str.contains("|".join(w), regex=True).to_numpy()  # noqa: E731
    mixed = has("uso misto")
    cat = np.select([has("predominância comercial"), has("predominância residencial"), has("garagem", "estacionamento"), has("hotel", "flat de uso comercial", "pensão", "hospedaria"),
                     has("escritório", "consultório"), has("indústria", "armaz", "depósito"), has("loja", "comércio", "serviço", "cinema", "teatro", "diversão"),
                     has("residência", "apartamento", "flat residencial", "cortiço")],
                    ["f_ret", "f_res", "f_par", "f_hot", "f_off", "f_ind", "f_ret", "f_res"], "f_oth")
    out = {k: np.where(cat == k, area, 0.0) for k in ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth")}
    out["f_res"] = np.where(mixed, area / 2, out["f_res"])
    out["f_off"] = np.where(mixed, area / 2, out["f_off"])
    out["f_oth"] = np.where(mixed, 0.0, out["f_oth"])
    return out


def lots(u: pd.DataFrame) -> gpd.GeoDataFrame:
    # the lots, and the condominium lots (lot 0000) fetched on their own: their status is null, which the main filter drops
    parts = [gpd.read_parquet(f) for d in ("lots", "lots_condo") for f in sorted((D / d).glob("page_*.parquet"))]
    keep = ["cd_setor_fiscal", "cd_quadra_fiscal", "cd_lote", "cd_condominio", "geometry"]
    g = gpd.GeoDataFrame(pd.concat([x[keep] for x in parts], ignore_index=True), crs=parts[0].crs).to_crs(CRS)
    g = g.drop_duplicates(["cd_setor_fiscal", "cd_quadra_fiscal", "cd_lote", "cd_condominio"])
    c = g["cd_condominio"].fillna("00").astype(str).str.zfill(2)
    g["key"] = np.where(c.eq("00"), g["cd_setor_fiscal"].astype(str) + g["cd_quadra_fiscal"].astype(str) + g["cd_lote"].astype(str),
                        g["cd_setor_fiscal"].astype(str) + g["cd_quadra_fiscal"].astype(str) + "C" + c)
    g = g.dissolve("key", as_index=False)[["key", "geometry"]] if g["key"].duplicated().any() else g[["key", "geometry"]]
    a = u.sort_values("value", ascending=False).groupby("key").agg(desc=("use", "first"), tax=("tax", "sum"), value=("value", "sum"), land=("land", "sum"), floor=("floor", "sum"), homes=("homes", "sum"),
                             apt=("apt", "sum"), com=("com", "sum"), vac=("vac", "sum"), n=("counted", "sum"), units=("tax", "size"), imm=("imm", "sum"),
                             **{k: (k, "sum") for k in ("f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth")})
    p = g.merge(a, left_on="key", right_index=True, how="left")
    for col in ("tax", "value", "land", "floor", "homes", "apt", "com", "vac", "n", "units", "imm", "f_res", "f_off", "f_ret", "f_hot", "f_ind", "f_par", "f_oth"):
        p[col] = p[col].fillna(0.0)
    p["desc"] = p["desc"].fillna("")
    p.attrs["unplaced"] = {"units": int(a.loc[~a.index.isin(g["key"]), "units"].sum()), "tax": float(a.loc[~a.index.isin(g["key"]), "tax"].sum())}
    # on the roll: a lot with units in the cadastre that aren't all immune. Modest homes exempt by value are on it, taxed at
    # nothing, and stay houses or flats; only lots off the roll (public land, temples) are exempt land
    p["roll"] = (p["units"] > 0) & (p["imm"] < p["units"])
    n = p["n"].clip(lower=1)
    p["group"] = np.select([~p["roll"], (p["vac"] > 0) & (p["vac"] >= p["units"]), p["com"] * 2 > n, (p["apt"] > 0) | (p["homes"] > 2), p["homes"] > 0],
                           ["exempt", "vacant", "commercial", "flats", "houses"], "commercial")
    p["geometry"] = shapely.make_valid(p.geometry.values)
    return p[p.geometry.area > 0].reset_index(drop=True)


def streets() -> gpd.GeoSeries:
    parts = [gpd.read_parquet(f) for f in sorted((D / "streets").glob("page_*.parquet"))]
    s = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs).to_crs(CRS)
    return s.geometry[s.geom_type.isin(["LineString", "MultiLineString"])]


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
    computed = float(u["tax"].sum())
    u["tax"] *= IPTU_2025 / computed
    stamp(f"units: {len(u):,}; computed IPTU R$ {computed / 1e6:,.0f}M, scaled x{IPTU_2025 / computed:.3f}; value R$ {u['value'].sum() / 1e9:,.0f}bn")
    p = lots(u)
    stamp(f"lots: {len(p):,}; units not on a lot {p.attrs['unplaced']['units']:,} (R$ {p.attrs['unplaced']['tax'] / 1e6:,.1f}M)")
    # exempt homes are served like any other: the taxed-lot costs go to every built lot on the roll, whatever its bill
    p["taxed"] = p["roll"]
    p["served"] = p["roll"] & (p["floor"] > 0)
    rules, left = budget()
    rd = streets()
    stamp(f"streets: {len(rd):,} segments, {rd.length.sum() / 1000:,.0f} km")
    cost, info = spread(p, rd, rules)
    stamp("spread")
    k = p["tax"].sum() / cost.sum()
    p["cost"] = cost * k
    p["net"] = p["tax"] - p["cost"]
    p["cls"] = p["group"].map(CLASS).fillna("other")
    p = classify(p, other_group="other", homes_by_lot=True)  # subgroups; transport and utilities to other
    gr = grid(p, ["tax", "cost", "net", "value", "land"])
    stamp("grid")
    meta = {"slug": SLUG, "name": "São Paulo", "country": "Brazil", "centre": [-23.55, -46.63], "year": 2026, "currency": "BRL", "heights": False,
            "tax_word": "property tax (IPTU)"}
    write_grid(gr, CRS, WEB / SLUG / "grid.geojson", meta)
    groups = groups_table(p, LABELS)
    for r in groups:
        r["class"] = CLASS.get(r["key"], "other")
    summary = {**meta, "tax_total": float(p["tax"].sum()), "budget": {**info, "rules": rules, "left_out_by_function": left}, "cost_to_tax": float(k),
               "left_out": float(sum(left.values())), "lot_ha": float(p.geometry.area.sum() / 1e4), "cells": int(len(gr)),
               "cells_surplus": int((gr.net > 0).sum()), "cells_deficit": int((gr.net < 0).sum()), "surplus_total": float(gr.net[gr.net > 0].sum()),
               "median_net": float(gr.net.median()), "groups": groups, "iptu": {"computed": computed, "collected_2025": IPTU_2025},
               "unplaced": p.attrs["unplaced"]}
    write_json(WEB / SLUG / "summary.json", summary, pretty=True)
    print(f"São Paulo: tax R$ {summary['tax_total'] / 1e6:,.0f}M on {len(p):,} lots; spending R$ {sum(rules.values()) / 1e6:,.0f}M spread "
          f"({info.get('placed_pct', 0):.0f}% placed), costs scaled x{k:.3f}; {len(gr):,} squares, {summary['cells_surplus']:,} above zero; "
          f"homes {p['homes'].sum():,.0f}", flush=True)
    for r in groups:
        print(f"  {r['label']}: tax R$ {r['tax_ha']:,.0f}/ha, cost R$ {r['cost_ha']:,.0f}/ha on {r['lot_ha']:,.0f} ha (ratio {r['ratio'] or 0:.2f})")


if __name__ == "__main__":
    build()
