"""A compact form of each place's grid for the site: columns of integers instead of GeoJSON features, about a fifth
of the size before compression. Each square keeps its south-west corner (lon and lat in units of 1e-4 degrees, as the
GeoJSON rounds them, delta-coded along rows); its other three corners are one offset per place, since a 100 m square
keeps its shape across a city to within the GeoJSON's own rounding. Money is in hundreds, as the grid rounds it.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.compact measure montreal greater-montreal
"""
from __future__ import annotations

import gzip
import json
import statistics as st
import sys

from .common import WEB

Q = 10_000  # 1e-4 degrees, the GeoJSON's own rounding
MONEY = ("t", "c", "n")  # tax, cost and balance: whole hundreds in the grid


def encode(g: dict) -> dict:
    feats = g["features"]
    rings = [f["geometry"]["coordinates"][0] for f in feats]
    corner = [0] * len(rings)  # each ring's first point: the pipeline writes every square's ring in the same order, while a lowest-latitude
    # rule would flip between corners where a place's grid is turned against the meridians (London's British National Grid)
    sw = [(round(r[k][0] * Q), round(r[k][1] * Q)) for r, k in zip(rings, corner)]
    # the other three corners, going round the ring from the south-west one, as the place's median offsets
    offs = [[(round(r[(k + j) % 4][0] * Q) - x, round(r[(k + j) % 4][1] * Q) - y) for j in (1, 2, 3)] for r, k, (x, y) in zip(rings, corner, sw)]
    off = [[int(st.median(o[j][0] for o in offs)), int(st.median(o[j][1] for o in offs))] for j in range(3)]
    order = sorted(range(len(feats)), key=lambda i: (sw[i][1], sw[i][0]))
    xs, ys, px, py = [], [], 0, 0
    for i in order:
        xs.append(sw[i][0] - px); ys.append(sw[i][1] - py); px, py = sw[i]
    props = [feats[i]["properties"] for i in order]
    keys = sorted({k for p in props for k in p})
    cols, money = {}, []
    for k in keys:
        vals = [p.get(k) for p in props]
        if k in MONEY and all(v is None or v % 100 == 0 for v in vals):
            cols[k] = [None if v is None else int(v // 100) for v in vals]
            money.append(k)
        elif all(v is None or isinstance(v, str) and len(v) == 1 for v in vals):
            cols[k] = "".join(v or " " for v in vals)  # one-letter classes as one string
        elif all(v is None or isinstance(v, str) for v in vals):
            uniq = sorted({v for v in vals if v is not None})
            ix = {v: n for n, v in enumerate(uniq)}
            cols[k] = {"values": uniq, "index": [-1 if v is None else ix[v] for v in vals]}
        else:
            cols[k] = vals
    return {"meta": {**g["meta"], "format": "tc-grid-1", "q": Q, "corners": off, "money": money}, "x": xs, "y": ys, "cols": cols}


def decode(parts: list[dict]) -> list[dict]:
    """The site's decoder, in Python, to check the encoding: rows of corners and properties."""
    meta = parts[0]["meta"]
    xs = [v for p in parts for v in p["x"]]; ys = [v for p in parts for v in p["y"]]
    cols = {}
    for k, c in parts[0]["cols"].items():
        if isinstance(c, str):
            cols[k] = "".join(p["cols"][k] for p in parts)
        elif isinstance(c, dict):
            cols[k] = {"values": c["values"], "index": [v for p in parts for v in p["cols"][k]["index"]]}
        else:
            cols[k] = [v for p in parts for v in p["cols"][k]]
    q, (a, b, c3), rows, x, y = meta["q"], meta["corners"], [], 0, 0
    for i in range(len(xs)):
        x += xs[i]; y += ys[i]
        props = {}
        for k, col in cols.items():
            v = (None if col[i] == " " else col[i]) if isinstance(col, str) else (None if col["index"][i] < 0 else col["values"][col["index"][i]]) if isinstance(col, dict) else col[i]
            if v is not None:
                props[k] = v * 100 if k in meta["money"] else v
        rows.append({"sw": (x, y), "ring": [(x, y), (x + a[0], y + a[1]), (x + b[0], y + b[1]), (x + c3[0], y + c3[1])], **props})
    return rows


def write(src, dst, limit: int = 15_000_000) -> int:
    """The compact grid as grid.json, in parts under the host's file limit (the first carrying the metadata); returns the part count."""
    import math
    full = encode(json.loads(src.read_text()))
    size = len(json.dumps(full, separators=(",", ":")))
    n = max(1, math.ceil(size / limit))
    rows = len(full["x"]); per = math.ceil(rows / n)
    full["meta"]["parts"] = n
    for i in range(n):
        sl = slice(i * per, (i + 1) * per)
        cols = {k: (c[sl] if isinstance(c, (str, list)) else ({"values": c["values"], "index": c["index"][sl]} if i == 0 else {"index": c["index"][sl]})) for k, c in full["cols"].items()}
        part = {"x": full["x"][sl], "y": full["y"][sl], "cols": cols}
        if i == 0:
            part = {"meta": full["meta"], **part}
        (dst / ("grid.json" if i == 0 else f"grid-{i}.json")).write_text(json.dumps(part, separators=(",", ":"), ensure_ascii=False))
    return n


def check(slug: str) -> None:
    """Round trip: every square's properties exact, its south-west corner exact, its other corners within the rounding."""
    import tempfile
    from pathlib import Path
    g = json.loads((WEB / slug / "grid.geojson").read_text())
    with tempfile.TemporaryDirectory() as t:
        n = write(WEB / slug / "grid.geojson", Path(t), limit=4_000_000)
        parts = [json.loads((Path(t) / ("grid.json" if i == 0 else f"grid-{i}.json")).read_text()) for i in range(n)]
    rows = decode(parts)
    want = {}
    for f in g["features"]:
        pts = [(round(x * Q), round(y * Q)) for x, y in f["geometry"]["coordinates"][0][:4]]
        sw = pts[0]
        want.setdefault(sw, []).append((json.dumps(f["properties"], sort_keys=True), pts))
    bad, worst = 0, 0
    for r in rows:
        props = json.dumps({k: v for k, v in r.items() if k not in ("sw", "ring")}, sort_keys=True)
        cands = want.get(r["sw"], [])
        hit = next((c for c in cands if c[0] == props), None)
        if hit is None:
            bad += 1
            continue
        for p in hit[1]:
            worst = max(worst, min(max(abs(p[0] - q[0]), abs(p[1] - q[1])) for q in r["ring"]))
    print(f"{slug}: {len(rows):,} squares (GeoJSON {len(g['features']):,}) in {n} parts; {bad} without an exact match; worst corner off by {worst} x 1e-4 degrees", flush=True)


def measure(slugs: list[str]) -> None:
    for slug in slugs:
        raw = (WEB / slug / "grid.geojson").read_bytes()
        c = json.dumps(encode(json.loads(raw)), separators=(",", ":")).encode()
        print(f"{slug}: GeoJSON {len(raw) / 1e6:.1f} MB (gzip {len(gzip.compress(raw, 6)) / 1e6:.1f}), compact {len(c) / 1e6:.1f} MB (gzip {len(gzip.compress(c, 6)) / 1e6:.1f})", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure(sys.argv[2:])
    elif sys.argv[1] == "check":
        for s in sys.argv[2:]:
            check(s)
