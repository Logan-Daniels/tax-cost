"""Shared steps for every city: costs along streets and by lot area, the balance in tax terms, the hectare grid and
the web outputs. Each city's builder supplies its lots (tax, values, group, taxed or not), its streets and its budget
split into the four ways of spreading it (see DECISIONS.md)."""
from __future__ import annotations

import json
import os
import sys
import math
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry import mapping

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
# TC_WEB sends a build's output somewhere else (the lot audit rebuilds every place into a scratch folder)
WEB = Path(os.environ["TC_WEB"]) if os.environ.get("TC_WEB") else ROOT / "data" / "web"
CELL, STEP, REACH = 100, 10, 60  # 100 m squares; street points every 10 m, to the nearest lot within 60 m
WAYS = ("streets", "every_lot", "taxed_lot")  # how each budget line is spread; anything else is left out
# land use classes shared by every city, for the map's colours; one letter each in the grid
TOWER_STOREYS = 5  # apartments and condominiums of five storeys or more count as mid- and high-rise on the map
CODES = {"houses": "h", "multi": "m", "tower": "r", "commercial": "c", "industrial": "i", "public": "p", "vacant": "v", "other": "o"}


def sig(x: float, n: int = 2) -> float:
    if x == 0 or not math.isfinite(x):
        return 0.0
    return round(x, -int(math.floor(math.log10(abs(x)))) + (n - 1))


def write_json(path: Path, obj, pretty: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1 if pretty else None, separators=None if pretty else (",", ":"), ensure_ascii=False))


def points(lines: gpd.GeoSeries) -> gpd.GeoSeries:
    """Points every STEP metres along each line (at least one per line)."""
    out = []
    for geom in lines:
        if geom is None or geom.is_empty:
            continue
        for part in getattr(geom, "geoms", [geom]):
            if part.geom_type not in ("LineString", "LinearRing") or part.length == 0:
                continue
            n = max(1, int(round(part.length / STEP)))
            out.extend(shapely.line_interpolate_point(part, (np.arange(n) + 0.5) / n, normalized=True))
    return gpd.GeoSeries(out, crs=lines.crs)


def spread(lots: gpd.GeoDataFrame, streets: gpd.GeoSeries, budget: dict[str, float]) -> tuple[pd.Series, dict]:
    """Each lot's share of the budget: street spending by the street beside it, the every-lot services by lot area,
    the taxed-lot services by taxed lot area. The street points that find no lot are spread like everything else, so
    the shares add up to the whole budget."""
    if not sum(v for v in budget.values() if v == v) > 0:
        print("  WARNING: spread() was given no spending (the budget totals nothing): every lot's cost will be 0, and scaling to the tax will fail", flush=True)
    area = lots.geometry.area
    cost = pd.Series(0.0, index=lots.index)
    pts = points(streets)
    row = 0
    if len(pts):
        P = gpd.GeoDataFrame(geometry=pts)
        cand = lots[["geometry"]]
        inside = gpd.sjoin(P, cand, how="inner", predicate="within")
        if inside.index.nunique() > 0.5 * len(pts):  # the parcel map includes the streets themselves (right-of-way parcels, as in
            counts = inside.groupby("index_right").size()  # Boston, Saint Paul and Nashville): untaxed lots holding 30 m or more of
            untaxed = ~(lots["taxed"] if "taxed" in lots else lots["tax"] > 0).astype(bool)  # centreline are streets, so each street point goes
            row_like = counts.index[(counts >= 3) & untaxed.reindex(counts.index).fillna(False).values]  # to the lots beside the street; taxed
            # lots that reach the road's centre, common in townships and London's output areas, keep their frontage
            cand = cand.drop(index=row_like)
            row = len(row_like)
        hit = gpd.sjoin_nearest(P, cand, how="inner", max_distance=REACH)
        hit = hit[~hit.index.duplicated()]
        share = hit.groupby("index_right").size() / len(pts)
        cost += cost.index.map(share).fillna(0).values * budget["streets"]
    else:  # a place with no streets of its own (an island of cottages): its street spending goes with the rest
        hit = pts
    cost += area / area.sum() * budget["every_lot"]
    served = area * lots["served" if "served" in lots else "taxed"]  # taxed lots with buildings: police, fire and the rest serve people and buildings
    cost += served / served.sum() * budget["taxed_lot"]
    total = sum(budget[w] for w in WAYS)
    cost *= total / cost.sum()
    km = float(streets.length.sum() / 1000)
    return cost, {"street_km": km, "street_points": len(pts), "row_lots_skipped": row, "placed_pct": len(hit) / len(pts) * 100 if len(pts) else 0.0,
                  "per_m": budget["streets"] / (km * 1000), **{w: budget[w] for w in WAYS}, "total": total}


DENSITY = ("homes", "floor")  # dwelling units, and building floor area in square metres


def grid(lots: gpd.GeoDataFrame, cols: list[str]) -> pd.DataFrame:
    """Every lot's columns shared over 100 m squares by area of overlap; one row per square with any lot in it."""
    if os.environ.get("TC_LOT_AUDIT"):  # one line per call: every lot's money checked before it's shared over squares
        rec = {"run": " ".join(sys.argv[1:]), "module": Path(sys.argv[0]).stem, "lots": int(len(lots))}
        for c in ("tax", "cost", "value", "land"):
            if c in lots:
                v = pd.to_numeric(lots[c], errors="coerce")
                rec[c] = {"neg": int((v < 0).sum()), "neg_sum": float(v[v < 0].sum()), "nan": int(v.isna().sum()), "inf": int(np.isinf(v).sum()),
                          "sum": float(v[np.isfinite(v)].sum()), "max": float(v.max()), "max_share": float(v.max() / v[v > 0].sum()) if (v > 0).any() else 0.0}
        with open(os.environ["TC_LOT_AUDIT"], "a") as f:
            f.write(json.dumps(rec) + "\n")
    for c in ("tax", "cost"):
        if c in lots and (pd.to_numeric(lots[c], errors="coerce") < 0).any():
            neg = pd.to_numeric(lots[c], errors="coerce")
            print(f"  WARNING: {int((neg < 0).sum()):,} lots with negative {c} ({neg[neg < 0].sum():,.0f}): a lot can't pay less than nothing; check the source", flush=True)
    xmin, ymin, xmax, ymax = lots.total_bounds
    x0, y0 = np.floor(xmin / CELL) * CELL, np.floor(ymin / CELL) * CELL
    nx, ny = int(np.ceil((xmax - x0) / CELL)), int(np.ceil((ymax - y0) / CELL))
    ii, jj = [a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")]
    cells = shapely.box(x0 + ii * CELL, y0 + jj * CELL, x0 + (ii + 1) * CELL, y0 + (jj + 1) * CELL)
    geoms = np.asarray(lots.geometry.values)
    pi, ci = shapely.STRtree(cells).query(geoms, predicate="intersects")
    a = shapely.area(shapely.intersection(geoms[pi], cells[ci]))
    ok = a > 0
    pi, ci, a = pi[ok], ci[ok], a[ok]
    f = a / shapely.area(geoms[pi])
    # density, where a city's data have it: dwelling units (homes) and building floor area (m²), shared like the tax
    cols = list(cols) + [c for c in DENSITY if c in lots and c not in cols and pd.to_numeric(lots[c], errors="coerce").fillna(0).sum() > 0]
    d = pd.DataFrame({"cell": ci, "lot_area": a, **{c: pd.to_numeric(lots[c], errors="coerce").fillna(0).values[pi] * f for c in cols}})
    g = d.groupby("cell").sum()
    g["x0"], g["y0"] = x0 + ii[g.index] * CELL, y0 + jj[g.index] * CELL
    if "cls" in lots:  # each square's land use: the classes' shares of its lot area, the largest first
        d["cls"] = lots["cls"].fillna("other").map(CODES).fillna("o").values[pi]
        share = d.groupby(["cell", "cls"])["lot_area"].sum().unstack(fill_value=0)
        share = share.div(share.sum(axis=1), axis=0)
        g["u"] = share.idxmax(axis=1).reindex(g.index)
        taxes = d.groupby(["cell", "cls"])["tax"].sum().unstack(fill_value=0) if "tax" in d else None
        g["ut"] = taxes.idxmax(axis=1).reindex(g.index).where(taxes.sum(axis=1).reindex(g.index) > 0, g["u"]) if taxes is not None else g["u"]
        g["mix"] = [",".join(f"{k}{round(v * 100)}" for k, v in row.sort_values(ascending=False).items() if v >= 0.05)
                    for _, row in share.reindex(g.index).iterrows()]
    if "sub" in lots:  # each square's subgroup (a shade of its class): the one with most of its lot area, where its lots have one
        d["sub"] = lots["sub"].fillna("").astype(str).values[pi]
        sh = d[d["sub"].ne("")].groupby(["cell", "sub"])["lot_area"].sum().unstack(fill_value=0)
        g["us"] = sh.idxmax(axis=1).reindex(g.index).fillna("") if len(sh) else ""
    if "mun" in lots:  # in a region, each square's municipality: the one with most of its lot area
        d["mun"] = lots["mun"].astype(str).values[pi]
        g["mn"] = d.groupby(["cell", "mun"])["lot_area"].sum().unstack(fill_value=0).idxmax(axis=1).reindex(g.index)
    return g


def diverging(vals: pd.Series) -> dict:
    v = vals[vals != 0].abs()
    side = lambda x: sorted({sig(float(np.quantile(x, q)), 2) for q in (0.5, 0.8, 0.95)}) if len(x) else [0]  # noqa: E731
    lo, hi = side(-vals[vals < 0]), side(vals[vals > 0])
    return {"breaks": [-x for x in reversed(lo)] + [0] + hi, "max": float(vals.max()), "min": float(vals.min()),
            "height_per_unit": 1500 / float(np.quantile(v, 0.999)), "diverging": True}


def scale(vals: pd.Series) -> dict:
    v = vals[vals > 0]
    if v.empty:  # a measure the city doesn't publish (Montréal's values)
        return {"breaks": [1.0], "max": 0.0, "height_per_unit": 0.0, "missing": True}
    breaks = sorted({sig(float(np.quantile(v, q)), 2) for q in (0.2, 0.4, 0.6, 0.8, 0.95, 0.99)})
    return {"breaks": breaks, "max": float(v.max()), "height_per_unit": 1500 / float(np.quantile(v, 0.999))}


def signed100(v: float) -> int:
    """The nearest $100, but never zero for a balance that isn't: a square paying $30 more than its services cost still pays its way."""
    r = int(round(v, -2))
    return r if r or not v else (100 if v > 0 else -100)


def write_grid(g: pd.DataFrame, crs, path: Path, meta: dict) -> None:
    """The squares as GeoJSON polygons in WGS84, with t (tax), c (cost), n (balance), v (value), l (land value),
    rounded to the nearest $100 (values to the nearest $1,000), and, where the city's lots carry them, h (homes) and f
    (building floor area, m²)."""
    to = Transformer.from_crs(crs, 4326, always_xy=True)
    feats = []
    for i, r in g.iterrows():
        xs = [r.x0, r.x0 + CELL, r.x0 + CELL, r.x0, r.x0]
        ys = [r.y0, r.y0, r.y0 + CELL, r.y0 + CELL, r.y0]
        lon, lat = to.transform(xs, ys)
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[round(a, 4), round(b, 4)] for a, b in zip(lon, lat)]]},  # about 10 m
                      "properties": {"t": int(round(r.tax, -2)), "c": int(round(r.cost, -2)), "n": signed100(r.net),
                                     "v": int(round(r.value / 1000)), "l": int(round(r.land / 1000)), "p": int(round(r.lot_area / 100)),
                                     **({"u": r.u, "ut": r.ut, "m": r.mix} if "u" in g else {}), **({"mn": r.mn} if "mn" in g else {}),
                                     **({"us": r.us} if "us" in g and r.us else {}),
                                     **({"h": round(float(r.homes), 1)} if "homes" in g else {}), **({"f": int(round(r.floor, -1))} if "floor" in g else {})}})
    measures = {"n": diverging(g.net), "t": scale(g.tax), "c": scale(g.cost), "v": {**scale(g.value / 1000), "mult": 1000}}
    if "homes" in g:  # homes per hectare (each square is a hectare)
        measures["h"] = scale(g.homes)
    if "floor" in g:  # floor area per hectare in m²: a floor-area ratio of f / 10,000
        measures["f"] = scale(g.floor)
    meta = {**meta, "measures": measures}
    write_json(path, {"type": "FeatureCollection", "meta": meta, "features": feats})


def groups_table(lots: gpd.GeoDataFrame, labels: dict[str, str]) -> list[dict]:
    """Tax, cost and balance per hectare of lot, by group, largest surplus first."""
    lots = lots.assign(ha=lots.geometry.area / 1e4)
    by = lots.groupby("group").agg(ha=("ha", "sum"), tax=("tax", "sum"), cost=("cost", "sum"), net=("net", "sum"), value=("value", "sum"))
    rows = [{"key": k, "label": labels.get(k, k), "lot_ha": float(r.ha), "tax": float(r.tax), "cost": float(r.cost), "net": float(r.net),
             "tax_ha": float(r.tax / r.ha), "cost_ha": float(r.cost / r.ha), "net_ha": float(r.net / r.ha),
             "ratio": float(r.tax / r.cost) if r.cost else None, "lot_share": float(r.ha / by.ha.sum() * 100),
             "tax_share": float(r.tax / by.tax.sum() * 100) if by.tax.sum() else 0.0} for k, r in by.iterrows()]
    if "sub" in lots:  # each group's subgroups, where its lots have them
        for r in rows:
            g = lots[lots["group"].eq(r["key"]) & lots["sub"].notna()]
            if g["sub"].isna().all():  # (a single subgroup is kept too, so a class's subgroups add up across its groups)
                continue
            sb = g.groupby("sub").agg(ha=("ha", "sum"), tax=("tax", "sum"), cost=("cost", "sum"), net=("net", "sum"))
            r["subs"] = sorted([{"key": k, "label": SUB_LABELS.get(k, k), "lot_ha": float(x.ha), "tax": float(x.tax), "cost": float(x.cost),
                                 "net_ha": float(x.net / x.ha) if x.ha else 0.0, "ratio": float(x.tax / x.cost) if x.cost else None,
                                 "share_of_group": float(x.ha / sb.ha.sum() * 100)} for k, x in sb.iterrows()], key=lambda x: -x["lot_ha"])
    return sorted(rows, key=lambda x: -x["net_ha"])


def fetch_to(url: str, dest: Path) -> Path:
    """Download url to dest once (kept for later runs)."""
    if not dest.exists():
        import requests
        dest.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(url, stream=True, timeout=900, headers={"User-Agent": "tax-cost research (logan-daniels.com)"}) as r:
            r.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.rename(dest)
    return dest


# ---- land-use subgroups (DECISIONS.md, 7 December 2026) ---------------------------------------------------------------
# Each lot keeps its builder's group and class; classify() adds a subgroup from the roll's own description (desc), shown as
# a shade of its class's colour. Airports, rail, ports and utilities move to the place's 'other' group whatever the roll
# calls them. Apartments and condominiums split by homes per hectare of lot where homes are known lot by lot.
SUB_LABELS = {"ml": "Low density", "mm": "Medium density", "mh": "High density",
              "co": "Offices", "cr": "Shops, restaurants and services", "ch": "Hotels", "cp": "Parking", "cx": "Other commercial",
              "il": "Light industry", "ih": "Heavy industry", "iw": "Warehouses and storage", "ix": "Other industrial",
              "pp": "Parks and open space", "pi": "Schools, hospitals and other institutions", "pg": "Government", "px": "Other public",
              "ot": "Transport and utilities", "ox": "Other"}
SUB_OF = {"m": ("ml", "mm", "mh"), "c": ("co", "cr", "ch", "cp", "cx"), "i": ("il", "ih", "iw", "ix"), "p": ("pp", "pi", "pg", "px"), "o": ("ot", "ox")}
DENSITY_BANDS = (60.0, 200.0)  # homes per hectare of lot: low under 60, medium 60 to 200, high over 200
_R = lambda *w: re.compile("|".join(w), re.I)  # noqa: E731
TRANSPORT = _R(r"\bair ?ports?\b", r"a[ée]roport", r"aeroporto", r"lufthavn", r"airfield", r"aviation", r"\bhangars?\b", r"\brail", r"railroad", r"chemin de fer",
               r"ferrovi", r"jernbane", r"\bports?\b(?! ?(au|of)\b)", r"harbou?r", r"marine terminal", r"\bwharf", r"\bdocks?\b", r"utilit(y|ies)", r"utilitaire",
               r"\bpower ?(plant|station|line|house)", r"substation", r"generating", r"hydro[- ]?(one|qu[ée]bec|electric|électrique)", r"electric(al)? (utility|company|transmission)",
               r"pipe ?line", r"gas (distribution|utility|transmission)", r"water (treatment|works|plant|tower|utility)", r"sewage", r"waste ?water", r"wastewater",
               r"[ée]puration", r"telecom", r"cell (tower|site)", r"transit (yard|garage|centre|center)", r"bus (garage|depot)", r"transport(ation)?\b(?! (company|services? (ltd|inc)))")
# private cemeteries and golf courses: open land, not commerce (a public one is a park)
OPEN_LAND = _R(r"cemeter", r"cimeti", r"cemit[ée]rio", r"kirkeg[åa]rd", r"\bgolf", r"burial")
RULES_SUB = {
    "c": [("ch", _R(r"\bhote?l", r"\bmotel", r"h[ôo]tel", r"\binns?\b", r"lodging", r"\bhostel", r"bed and breakfast", r"flat de uso comercial", r"hospedagem")),
          ("cp", _R(r"parking", r"stationnement", r"estacionamento", r"parkering", r"garagem", r"parkade", r"car park")),
          ("co", _R(r"office", r"bureau", r"escrit[óo]rio", r"consult[óo]rio", r"kontor", r"\bbank", r"banque", r"medical (office|clinic|building)", r"professional")),
          ("cr", _R(r"retail", r"\bstores?\b", r"\bshops?\b", r"shopping", r"\bmall\b", r"plaza", r"market", r"grocery", r"supermarket", r"restau?rant", r"food", r"\bbar\b",
                    r"tavern", r"\bpub\b", r"service station", r"gas station", r"fuel", r"\bauto", r"car wash", r"dealer", r"commerc(e|ial) de d[ée]tail", r"magasin",
                    r"\bloja", r"com[ée]rcio", r"butik", r"butikk", r"detail", r"salon", r"day ?care", r"funeral", r"theat", r"cinema", r"bowling", r"fitness",
                    r"service", r"conveni"))],
    "i": [("iw", _R(r"warehous", r"storage", r"distribution", r"logistic", r"entrep[ôo]t", r"armaz[ée]m", r"dep[óo]sito", r"\blager", r"mini ?ware", r"self[- ]storage",
                    r"truck terminal", r"freight")),
          ("ih", _R(r"heavy", r"refin", r"chemic", r"\bsteel", r"\bmill\b", r"mining", r"quarr", r"petrol", r"foundry", r"smelt", r"cement", r"asphalt", r"lourde",
                    r"pesad", r"packing plant", r"slaughter", r"\bpaper\b", r"pulp")),
          ("il", _R(r"light", r"l[ée]g[èe]re", r"\bleve\b", r"manufactur", r"assembl", r"fabric", r"small shops?", r"machine", r"workshop", r"industrial (park|condo)",
                    r"ind[úu]stria leve", r"brewer", r"bakery", r"laborator", r"research"))],
    "p": [("pp", _R(r"\bparks?\b", r"\bparcs?\b", r"\bparques?\b", r"recreation", r"r[ée]cr[ée]ati", r"playground", r"green ?space", r"open space", r"golf", r"cemeter",
                    r"cimeti", r"cemit[ée]rio", r"kirkeg[åa]rd", r"conservation", r"nature", r"preserve", r"greenway", r"\btrail", r"sports? (field|park|complex)",
                    r"stadium", r"arena", r"\bpool\b", r"zoo\b", r"garden", r"jardin", r"pra[çc]a", r"forest")),
          ("pi", _R(r"school", r"[ée]cole", r"escola", r"skole", r"college", r"coll[èe]ge", r"c[ée]gep", r"universit", r"campus", r"academ", r"education",
                    r"hospital", r"h[ôo]pital", r"hospital", r"sygehus", r"health", r"sant[ée]", r"sa[úu]de", r"clinic", r"church", r"[ée]glise", r"igreja",
                    r"kirke", r"worship", r"religio", r"templ", r"mosque", r"synagog", r"chapel", r"charit", r"nonprofit", r"non-profit", r"museum", r"library",
                    r"biblioth", r"biblioteca", r"institution", r"nursing", r"aged", r"cultur", r"asilo", r"orfanato", r"lodge")),
          ("pg", _R(r"govern", r"municipal", r"\bcity\b", r"\bcounty\b", r"\bstate\b", r"federal", r"provinc", r"crown", r"\bville\b", r"municipalit", r"prefeitura",
                    r"kommun", r"governo", r"public works", r"police", r"fire (station|hall|department)", r"court", r"jail", r"prison", r"military", r"armou?ry",
                    r"\bpost office", r"housing authority", r"\bmet(ropolitan)? auth", r"board of educ"))],
}


def classify(lots: gpd.GeoDataFrame, other_group: str = "other", homes_by_lot: bool = True, desc: str = "desc",
             farm_group: str | None = None) -> gpd.GeoDataFrame:
    """Adds 'sub' (a subgroup code) to the lots, moves airports, rail, ports and utilities to the place's 'other' group, and
    folds storey-based 'tower' into 'multi' (housing is split by homes per hectare of lot instead). The roll's own words
    are in lots[desc]; homes_by_lot says whether lots['homes'] are counted lot by lot (not spread from census areas).
    With TC_LANDUSE_AUDIT set, writes the place's largest lots by subgroup and its flags for review."""
    p = lots.copy()
    text = p[desc].fillna("").astype(str) if desc in p else pd.Series("", index=p.index)
    cls = p["cls"].fillna("other").replace({"tower": "multi"})
    mapped = special_share(p) >= 0.5  # at least half inside an airport, railway land, a port or a utility works on OpenStreetMap
    moved = (text.str.contains(TRANSPORT) | mapped) & ~cls.isin(["houses", "multi"])
    opened = text.str.contains(OPEN_LAND) & cls.isin(["commercial", "industrial"]) & ~moved
    before = {"moved": int(moved.sum()), "moved_ha": float(p.geometry.area[moved].sum() / 1e4), "by_osm": int((mapped & ~text.str.contains(TRANSPORT) & moved).sum()),
              "moved_from": p.loc[moved, "group"].value_counts().head(6).to_dict() if "group" in p else {}}
    if moved.any() or opened.any():
        p.loc[moved | opened, "group"] = other_group
        cls[moved | opened] = "other"
    before["open_land"] = {"lots": int(opened.sum()), "ha": float(p.geometry.area[opened].sum() / 1e4)}
    # a commercial lot over 50 ha paying under a quarter of commercial land's effective rate on its own value is mostly
    # exempt land under a few taxed leases (an airport's, a university's): it goes to 'other' too. (Measured on value, not
    # per hectare, so a large ordinary site, an office campus or a hospital paying the usual rate, stays.)
    if "tax" in p and "value" in p:
        ha = p.geometry.area / 1e4
        tx = pd.to_numeric(p["tax"], errors="coerce").fillna(0)
        val = pd.to_numeric(p["value"], errors="coerce").fillna(0)
        low = pd.Series(False, index=p.index)
        m = cls.eq("commercial") & (val > 0) & (tx > 0)
        if m.sum() >= 20 and val[m].sum() > 0:
            rate = float(tx[m].sum() / val[m].sum())
            low = cls.eq("commercial") & (ha > 50) & (val > 0) & (tx < 0.25 * rate * val)
        if low.any():
            p.loc[low, "group"] = other_group
            cls[low] = "other"
    else:
        ha, low = p.geometry.area / 1e4, pd.Series(False, index=p.index)
    before["large_low_tax"] = {"lots": int(low.sum()), "ha": float(ha[low].sum()), "desc": text[low].str.slice(0, 50).head(6).tolist()}
    # rural land with a house on it is not housing land: a house lot over 10 ha with at most two homes, or an apartment
    # lot over 50 ha with under one home a hectare (farms and woods with a farmhouse, which rolls class by the dwelling),
    # goes to the place's farm group (or 'other')
    ha_ = p.geometry.area / 1e4
    homes_ = pd.to_numeric(p["homes"], errors="coerce").fillna(0) if "homes" in p else pd.Series(0.0, index=p.index)
    rural = (cls.eq("houses") & (ha_ > 10) & (homes_ <= 2)) | (cls.eq("multi") & (ha_ > 50) & (homes_ < ha_))
    if rural.any():
        fg = farm_group or ("farm" if "group" in p and p["group"].eq("farm").any() else other_group)
        p.loc[rural, "group"] = fg
        cls[rural] = "other"
    before["rural"] = {"lots": int(rural.sum()), "ha": float(ha_[rural].sum())}
    p["cls"] = cls
    sub = pd.Series(None, index=p.index, dtype=object)
    for code, rules in RULES_SUB.items():
        name = {v: k for k, v in CODES.items()}[code]
        m = cls.eq(name)
        hits = pd.DataFrame({key: text[m].str.contains(rx) for key, rx in rules}, index=text[m].index)
        n = hits.sum(axis=1)
        sub[m] = code + "x"  # no match, or words of more than one subgroup ("Recreational / Institutional", "retail/office"): left unsplit
        one = n.eq(1)
        sub.loc[one[one].index] = hits[one].idxmax(axis=1)
    o = cls.eq("other")
    sub[o] = np.where(text[o].str.contains(TRANSPORT) | moved[o] | mapped[o], "ot", "ox")
    if homes_by_lot and "homes" in p:
        m = cls.eq("multi")
        dens = pd.to_numeric(p.loc[m, "homes"], errors="coerce").fillna(0) / (p.geometry.area[m] / 1e4).clip(lower=1e-6)
        sub[m] = np.where(dens < DENSITY_BANDS[0], "ml", np.where(dens <= DENSITY_BANDS[1], "mm", "mh"))
        sub[m & (pd.to_numeric(p["homes"], errors="coerce").fillna(0) <= 0)] = None
    p["sub"] = sub
    if os.environ.get("TC_LANDUSE_AUDIT"):
        a = p.assign(ha=p.geometry.area / 1e4, d=text.str.slice(0, 90))
        big = a[a["cls"].isin(["houses", "multi", "commercial", "industrial"]) & (a["ha"] > 100)]
        top = {f"{c}/{s or '-'}": g.nlargest(8, "ha")[["d", "ha", "tax"]].round(1).values.tolist()
               for (c, s), g in a.groupby([a["cls"], a["sub"].fillna("-")])}
        rec = {"module": Path(sys.argv[0]).stem, "argv": " ".join(sys.argv[1:]), "lots": int(len(p)), "moved_to_other": before,
               "over_100ha_in_built_groups": big.nlargest(12, "ha")[["cls", "d", "ha"]].round(1).values.tolist(),
               "unsplit_share": {c: float(a.loc[a["cls"].eq(c) & a["sub"].fillna("").str.endswith("x"), "ha"].sum() / max(a.loc[a["cls"].eq(c), "ha"].sum(), 1e-9))
                                 for c in ("commercial", "industrial", "public")},
               "area_by_sub": a.groupby(a["sub"].fillna(a["cls"]))["ha"].sum().round(0).to_dict(), "largest": top}
        with open(os.environ["TC_LANDUSE_AUDIT"], "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
    return p




OVERPASS = ["https://overpass.kumi.systems/api/interpreter", "https://overpass.private.coffee/api/interpreter", "https://overpass-api.de/api/interpreter",
            "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
_SPECIAL_TAGS = ('way["aeroway"="aerodrome"]', 'relation["aeroway"="aerodrome"]', 'way["landuse"="railway"]', 'relation["landuse"="railway"]',
                 'way["landuse"="port"]', 'relation["landuse"="port"]', 'way["industrial"="port"]', 'way["power"="plant"]',
                 'relation["power"="plant"]', 'way["man_made"~"^(wastewater_plant|water_works)$"]', 'relation["man_made"~"^(wastewater_plant|water_works)$"]')


def osm_special(bounds4326, crs) -> gpd.GeoSeries:
    """OpenStreetMap's airports, railway land, ports, power plants, and water and wastewater works in a
    box (west, south, east, north in degrees), as polygons in crs; fetched once per box (tiles of about 0.4 degrees, since
    the public Overpass servers drop heavy queries) and kept under data/raw/osm_special/."""
    import hashlib
    import time
    import requests
    w, s_, e, n = [float(v) for v in bounds4326]
    key = hashlib.md5(f"{w:.3f},{s_:.3f},{e:.3f},{n:.3f}".encode()).hexdigest()[:12]
    f = RAW / "osm_special" / f"{key}.geojson"
    # a cached box with tiles the servers didn't answer is used as it is: tools/osm_prefetch.py fills those gaps slowly,
    # since refetching whole boxes at build time only adds to the load that gets this machine rate-limited
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        feats, seen, skipped, fails = [], set(), [], 0
        ny, nx = max(1, math.ceil((n - s_) / 0.4)), max(1, math.ceil((e - w) / 0.4))
        for i in range(ny):
            for j in range(nx):
                bb = f"{s_ + i * (n - s_) / ny:.5f},{w + j * (e - w) / nx:.5f},{s_ + (i + 1) * (n - s_) / ny:.5f},{w + (j + 1) * (e - w) / nx:.5f}"
                if fails >= 2:  # the servers are refusing this machine: note the rest for tools/osm_prefetch.py and go on
                    skipped.append(bb)
                    continue
                q = "[out:json][timeout:80];(" + "".join(f"{t}({bb});" for t in _SPECIAL_TAGS) + ");out geom;"
                els = None
                for attempt in range(4):
                    try:
                        r = requests.post(OVERPASS[attempt % len(OVERPASS)], data={"data": q}, timeout=100, headers={"User-Agent": "tax-cost research (logan-daniels.com)"})
                        r.raise_for_status()
                        js = r.json()
                        if "error" in str(js.get("remark", "")).lower():  # a query that timed out comes back as JSON with no elements and a remark
                            raise ValueError(js["remark"])
                        els = js.get("elements", [])
                        break
                    except (requests.RequestException, ValueError):
                        time.sleep(20)
                if els is None:  # a tile the servers won't answer is skipped (and noted), not a reason to stop the build
                    print(f"  osm_special: tile {bb} skipped (Overpass didn't answer)", flush=True)
                    skipped.append(bb)
                    fails += 1
                    continue
                fails = 0
                for el in els:
                    if (el["type"], el["id"]) in seen:
                        continue
                    seen.add((el["type"], el["id"]))
                    lines = []
                    if el["type"] == "way" and len(el.get("geometry", [])) >= 4:
                        lines = [[(pt["lon"], pt["lat"]) for pt in el["geometry"]]]
                    elif el["type"] == "relation":
                        lines = [[(pt["lon"], pt["lat"]) for pt in m.get("geometry", [])] for m in el.get("members", []) if m.get("role") in ("outer", "") and len(m.get("geometry", [])) >= 2]
                    polys = list(shapely.polygonize([shapely.LineString(x) for x in lines if len(x) >= 2]).geoms) if lines else []
                    tags = el.get("tags", {})
                    kind = "airport" if tags.get("aeroway") else "rail" if tags.get("landuse") == "railway" else "port" if "port" in (tags.get("landuse"), tags.get("industrial")) else "utility"
                    feats += [{"type": "Feature", "properties": {"kind": kind}, "geometry": shapely.geometry.mapping(pl)} for pl in polys if pl.area > 0]
                time.sleep(2)
        if skipped:
            print(f"  osm_special: {len(skipped)} of {nx * ny} tiles left for tools/osm_prefetch.py", flush=True)
        f.write_text(json.dumps({"type": "FeatureCollection", "features": feats, "skipped_tiles": skipped}))
    g = gpd.read_file(f)
    if g.empty:
        return gpd.GeoSeries([], crs=crs)
    return g.set_crs(4326, allow_override=True).to_crs(crs).geometry.make_valid()


def osm_tile(bb: str, pause: float = 20.0, tries: int = 4) -> list | None:
    """One tile's special land from Overpass (bb as 'south,west,north,east'), as GeoJSON features, or None if no server
    answers with real data."""
    import time
    import requests
    q = "[out:json][timeout:80];(" + "".join(f"{t}({bb});" for t in _SPECIAL_TAGS) + ");out geom;"
    for attempt in range(tries):
        try:
            r = requests.post(OVERPASS[attempt % len(OVERPASS)], data={"data": q}, timeout=100, headers={"User-Agent": "tax-cost research (logan-daniels.com)"})
            r.raise_for_status()
            js = r.json()
            if "error" in str(js.get("remark", "")).lower():
                raise ValueError(js["remark"])
            break
        except (requests.RequestException, ValueError):
            time.sleep(pause)
    else:
        return None
    feats, seen = [], set()
    for el in js.get("elements", []):
        if (el["type"], el["id"]) in seen:
            continue
        seen.add((el["type"], el["id"]))
        lines = []
        if el["type"] == "way" and len(el.get("geometry", [])) >= 4:
            lines = [[(pt["lon"], pt["lat"]) for pt in el["geometry"]]]
        elif el["type"] == "relation":
            lines = [[(pt["lon"], pt["lat"]) for pt in m.get("geometry", [])] for m in el.get("members", []) if m.get("role") in ("outer", "") and len(m.get("geometry", [])) >= 2]
        polys = list(shapely.polygonize([shapely.LineString(x) for x in lines if len(x) >= 2]).geoms) if lines else []
        tags = el.get("tags", {})
        kind = "airport" if tags.get("aeroway") else "rail" if tags.get("landuse") == "railway" else "port" if "port" in (tags.get("landuse"), tags.get("industrial")) else "utility"
        feats += [{"type": "Feature", "properties": {"kind": kind, "osm": f"{el['type']}/{el['id']}"}, "geometry": shapely.geometry.mapping(pl)} for pl in polys if pl.area > 0]
    return feats


def special_share(lots: gpd.GeoDataFrame) -> pd.Series:
    """Each lot's share of its area inside OpenStreetMap's special land (osm_special), 0 where there's none."""
    out = pd.Series(0.0, index=lots.index)
    try:
        sp = osm_special(lots.to_crs(4326).total_bounds, lots.crs)
    except Exception as e:  # noqa: BLE001 - no network: the roll's words still classify
        print(f"  osm_special unavailable ({e}); special land from the roll's words only", flush=True)
        return out
    if sp.empty:
        return out
    u = shapely.union_all(sp.values)
    geoms = np.asarray(lots.geometry.values)
    idx = shapely.STRtree(geoms).query(u, predicate="intersects")
    if len(idx):
        a = shapely.area(shapely.intersection(geoms[idx], u))
        out.iloc[idx] = a / np.maximum(shapely.area(geoms[idx]), 1e-9)
    return out



# Florida's Department of Revenue land-use codes (DOR_UC), as published with every county's tax roll, in classify()'s words
FL_DOR = {"011": "retail store", "012": "retail store office", "013": "department store", "014": "supermarket", "015": "shopping center", "016": "shopping center",
          "017": "office", "018": "office", "019": "medical office", "020": "airport bus terminal marine terminal", "021": "restaurant", "022": "restaurant",
          "023": "bank office", "024": "insurance office", "025": "repair service", "026": "service station", "027": "auto dealer", "028": "parking",
          "029": "wholesale", "030": "florist greenhouse", "032": "theatre", "033": "bar", "034": "bowling arena", "035": "tourist attraction", "038": "golf",
          "039": "hotel motel", "041": "light manufacturing", "042": "heavy industry", "043": "lumber yard", "044": "packing plant", "045": "brewery",
          "046": "food processing", "047": "mineral processing heavy", "048": "warehouse distribution", "049": "open storage", "071": "church", "072": "private school college",
          "073": "hospital", "074": "home for the aged", "075": "nonprofit charitable", "076": "cemetery", "077": "club lodge", "078": "nursing", "079": "cultural",
          "081": "military government", "082": "park forest recreation", "083": "public school", "084": "college", "085": "hospital", "086": "county government",
          "087": "state government", "088": "federal government", "089": "municipal government", "091": "utility", "092": "mining petroleum", "094": "road right of way",
          "096": "sewage solid waste", "097": "park outdoor recreation", "098": "railroad centrally assessed rail"}


def fl_dor_text(code) -> str:
    c = re.sub(r"\D", "", str(code)).zfill(3)[-3:]
    return FL_DOR.get(c, "")


CUBF_HEAVY = ("29", "31", "36", "37", "38")  # paper, primary metals, mineral products, petroleum and coal, chemicals


def cubf_text(code) -> str:
    """Words for Quebec's land-use code (CUBF, Manuel d'évaluation foncière), for classify(): its classes are structured by
    their first digits (4 transport, communications and utilities; 5 commerce; 6 services; 7 culture and recreation)."""
    c = re.sub(r"\D", "", str(code))[:4]
    if len(c) < 2:
        return ""
    two, three = c[:2], c[:3]
    if two[0] in "23":
        return "heavy industry" if two in CUBF_HEAVY else "light manufacturing"
    t4 = {"41": "rail", "42": "transportation terminal", "43": "airport", "44": "port", "45": "road right of way", "46": "parking", "47": "telecom",
          "48": "utility", "49": "transportation"}
    if two in t4:
        return t4[two]
    if two == "51":
        return "wholesale"
    if two == "58":
        return {"581": "restaurant", "582": "bar", "583": "hotel"}.get(three, "restaurant")
    if three == "624":
        return "cemetery"
    if two[0] == "5":
        return "retail store"
    t6 = {"60": "office building", "61": "office finance", "62": "personal service", "64": "repair service", "66": "construction contractor",
          "67": "government", "68": "school education", "69": "religious institution"}
    if three == "637":
        return "warehouse storage"
    if three == "651":
        return "medical clinic health"
    if two in ("63", "65"):
        return "professional office"
    if two in t6:
        return t6[two]
    t7 = {"71": "museum library culture", "72": "stadium arena", "73": "amusement", "74": "sports recreation", "75": "resort hotel", "76": "park"}
    if two in t7:
        return t7[two]
    if two[0] == "7":
        return "recreation"
    if two in ("84", "85"):
        return "mining quarry"
    if two[0] == "8":
        return "farm forest"
    if two == "92":
        return "water"
    return ""


RESIDENTIAL = ("houses", "townhouses", "condos", "apartments", "mixed")


def census_blocks(state: str, counties: tuple[str, ...], crs) -> gpd.GeoDataFrame:
    """The Census Bureau's 2020 blocks with housing units (TIGER/Line 2020 TABBLOCK20, HOUSING20) for some counties."""
    f = RAW / "census" / f"tl_2020_{state}_tabblock20.zip"
    if not f.exists():
        fetch_to(f"https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/tl_2020_{state}_tabblock20.zip", f)
    import pyogrio
    b = pyogrio.read_dataframe(f"zip://{f}", columns=["COUNTYFP20", "GEOID20", "HOUSING20"], where="HOUSING20 > 0")
    return b[b["COUNTYFP20"].isin(counties)].to_crs(crs)  # (the county test in OGR's SQL matches nothing here)


def statcan_das(pruid: str, crs) -> gpd.GeoDataFrame:
    """Canada's 2021 dissemination areas with their total private dwellings, from Esri Canada's republication of the census
    counts (StatsCan2021_Generalized, layer 0; Statistics Canada's own downloads sit behind a browser check). Named like
    the US blocks (GEOID20, HOUSING20) so census_homes takes either."""
    dest = RAW / "census" / f"das_2021_{pruid}.parquet"
    if not dest.exists():
        import requests
        url = "https://services.arcgis.com/wjcPoefzjpzCgffS/arcgis/rest/services/StatsCan2021_Generalized/FeatureServer/0/query"
        feats, off = [], 0
        while True:
            r = requests.get(url, timeout=300, params={"where": f"DAUID LIKE '{pruid}%'", "outFields": "DAUID,TotPrivDwellings2021", "outSR": 4326,
                                                       "f": "geojson", "resultOffset": off, "resultRecordCount": 2000})
            r.raise_for_status()
            got = r.json()["features"]
            feats += got
            if len(got) < 2000:
                break
            off += len(got)
        g = gpd.GeoDataFrame.from_features(feats, crs=4326)
        dest.parent.mkdir(parents=True, exist_ok=True)
        g.to_parquet(dest)
    g = gpd.read_parquet(dest)
    g = g.rename(columns={"DAUID": "GEOID20", "TotPrivDwellings2021": "HOUSING20"})
    g["HOUSING20"] = pd.to_numeric(g["HOUSING20"], errors="coerce").fillna(0)
    return g[g["HOUSING20"] > 0].to_crs(crs)


def census_homes(lots: gpd.GeoDataFrame, blocks: gpd.GeoDataFrame, residential: tuple[str, ...] = RESIDENTIAL) -> pd.Series:
    """Homes for cities whose rolls don't count dwellings: each 2020 census block's housing units shared among the
    residential lots whose interior points fall in it, by building value (value less land) or, without one, by lot
    area; a block whose homes find no residential lot shares them among all its lots by area."""
    pts = gpd.GeoDataFrame(geometry=lots.geometry.representative_point(), crs=lots.crs)
    j = gpd.sjoin(pts, blocks[["GEOID20", "HOUSING20", "geometry"]], how="inner", predicate="within")
    j = j[~j.index.duplicated()]
    res = lots.loc[j.index, "group"].isin(residential)
    bldg = (pd.to_numeric(lots.loc[j.index, "value"], errors="coerce").fillna(0) - pd.to_numeric(lots.loc[j.index, "land"], errors="coerce").fillna(0)).clip(lower=0)
    area = lots.loc[j.index].geometry.area
    w = pd.Series(np.where(bldg > 0, bldg, area), index=j.index).where(res, 0.0)
    wsum = w.groupby(j["GEOID20"]).transform("sum")
    asum = area.groupby(j["GEOID20"]).transform("sum")
    homes = np.where(wsum > 0, j["HOUSING20"] * w / wsum.replace(0, np.nan), j["HOUSING20"] * area / asum)
    return pd.Series(homes, index=j.index).reindex(lots.index).fillna(0.0)


def merge_stacked(p: gpd.GeoDataFrame, agg: dict[str, str], order: str | None = None, cover: float = 0.9) -> tuple[gpd.GeoDataFrame, int]:
    """One piece of land drawn more than once is one lot. Any two outlines each covering `cover` of the other are
    merged on the largest outline, their columns combined by `agg` ({column: "sum", "any", "max" or "first"}; "first"
    takes the member with the largest `order`, or the largest outline). Returns the lots and the number of copies
    folded. Without it the land, and the costs spread by area, count once per copy: Montréal's condominium complexes
    give each unit a copy of the common lot, and Chicago's Loop has air-rights and divided parcels on one outline."""
    g = p.geometry.values
    area = shapely.area(g)
    i, j = shapely.STRtree(g).query(g, predicate="intersects")
    keep = i < j
    i, j = i[keep], j[keep]
    b = shapely.bounds(g)
    w = np.clip(np.minimum(b[i, 2], b[j, 2]) - np.maximum(b[i, 0], b[j, 0]), 0, None)
    h = np.clip(np.minimum(b[i, 3], b[j, 3]) - np.maximum(b[i, 1], b[j, 1]), 0, None)
    box = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    near = w * h >= cover * np.maximum(box[i], box[j])  # only outlines whose boxes nearly coincide need the exact test
    i, j = i[near], j[near]
    same = shapely.area(shapely.intersection(g[i], g[j])) >= cover * np.maximum(area[i], area[j])  # each covering 90% of the other: copies, not a small lot inside a big one
    parent = list(range(len(g)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, c in zip(i[same], j[same]):
        ra, rc = find(int(a)), find(int(c))
        if ra != rc:
            parent[rc] = ra
    roots = [find(k) for k in range(len(g))]
    if len(set(roots)) == len(g):
        return p, 0
    q = p.assign(_root=roots, _area=area).sort_values(order or "_area", ascending=False)
    out = q.groupby("_root", sort=False).agg(**{k: (k, f) for k, f in agg.items()})
    geom = q.sort_values("_area", ascending=False).drop_duplicates("_root").set_index("_root").geometry
    return gpd.GeoDataFrame(out, geometry=geom.reindex(out.index).values, crs=p.crs).reset_index(drop=True), len(p) - len(out)


def stack_agg(p: gpd.GeoDataFrame, sums=("value", "land", "homes", "tax", "floor", "av", "units"), maxs=("storeys",)) -> dict[str, str]:
    """merge_stacked's rules for a builder's lot columns: money, land and homes summed, storeys their highest, yes/no
    columns any, the rest from the most valuable copy."""
    return {c: "sum" if c in sums else "max" if c in maxs else "any" if p[c].dtype == bool else "first" for c in p.columns if c != "geometry"}


def fold_point_copies(pts, area, min_area: float = 1000.0, tol: float = 0.01) -> list:
    """For rolls of points, each drawn as a square of its land area: a condominium complex's buildings can each carry
    the whole complex's land at points of their own, which would draw (and charge) the land once per building. Points
    with land areas of `min_area` or more, within `tol` of each other, whose centres lie within half a square's side,
    are copies of one parcel; returns the index labels of all but the first of each group, whose areas should count
    as zero (their values and taxes stay)."""
    idx = [i for i in area.index if area[i] >= min_area]
    if len(idx) < 2:
        return []
    g = np.asarray(pts.reindex(idx).values)
    a = area.reindex(idx).to_numpy(dtype=float)
    i, j = shapely.STRtree(g).query(g, predicate="dwithin", distance=np.sqrt(a) / 2)
    keep = (i < j) & (np.abs(a[i] - a[j]) <= tol * np.maximum(a[i], a[j]))
    parent = list(range(len(idx)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for x, y in zip(i[keep], j[keep]):
        rx, ry = find(int(x)), find(int(y))
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)
    return [idx[k] for k in range(len(idx)) if find(k) != k]


def fill_land(geom: np.ndarray, x: np.ndarray, y: np.ndarray, area: np.ndarray, land, cap: float, cell: float = 100.0) -> tuple[np.ndarray, dict]:
    """Units drawn as squares around points (rolls of points) can't be drawn at full size when they're large: a farm's
    square around its farmhouse would cover the neighbours and the road. So squares stop at `cap`, and each larger
    unit takes the rest of its land from the free cells nearest its point: cells of `cell` metres whose centres lie on
    `land` (the municipality, off water) and inside no unit's square, each going to the nearest unit still short of its
    land area, nearest pairs first, then further afield for units still short. Returns the new shapes and a summary."""
    from scipy.spatial import cKDTree
    big = np.where(area > cap)[0]
    out = {"units": int(len(big)), "wanted_ha": float(np.clip(area[big] - cap, 0, None).sum() / 1e4), "placed_ha": 0.0, "unplaced_ha": 0.0}
    if not len(big) or land is None or land.is_empty:
        out["unplaced_ha"] = out["wanted_ha"]
        return geom, out
    shapely.prepare(land)
    x0, y0, x1, y1 = land.bounds
    xs = np.arange(np.floor(x0 / cell) * cell + cell / 2, x1, cell)
    ys = np.arange(np.floor(y0 / cell) * cell + cell / 2, y1, cell)
    X, Y = [a.ravel() for a in np.meshgrid(xs, ys)]
    on = shapely.contains_xy(land, X, Y)
    X, Y = X[on], Y[on]
    occupied = np.zeros(len(X), bool)
    pi, _ = shapely.STRtree(geom).query(shapely.points(X, Y), predicate="within")
    occupied[pi] = True
    fx, fy = X[~occupied], Y[~occupied]
    left = np.floor((area[big] - cap) / cell ** 2 + 0.5).astype(int)
    owner = np.full(len(fx), -1)
    k = 16
    while left.sum() > 0:
        units, free = np.where(left > 0)[0], np.where(owner < 0)[0]
        if not len(free):
            break
        kk = min(k, len(units))
        d, j = cKDTree(np.c_[x[big[units]], y[big[units]]]).query(np.c_[fx[free], fy[free]], k=kk)
        d, j = d.reshape(len(free), kk), j.reshape(len(free), kk)
        order = np.argsort(d, axis=None, kind="stable")
        cells, who = free[order // kk], units[j.ravel()[order]]
        before = left.sum()
        for c, u in zip(cells.tolist(), who.tolist()):
            if owner[c] < 0 and left[u] > 0:
                owner[c] = u
                left[u] -= 1
        if left.sum() == before or kk == len(units):
            break
        k *= 4
    new = geom.copy()
    got = owner >= 0
    for u in np.unique(owner[got]):
        c = np.where(owner == u)[0]
        boxes = shapely.box(fx[c] - cell / 2, fy[c] - cell / 2, fx[c] + cell / 2, fy[c] + cell / 2)
        new[big[u]] = shapely.union_all(np.append(boxes, geom[big[u]]))
    out["placed_ha"] = float(got.sum() * cell ** 2 / 1e4)
    out["unplaced_ha"] = float(left.sum() * cell ** 2 / 1e4)
    return new, out
