"""OpenStreetMap special land from Geofabrik's regional extracts, for when the public Overpass servers are down: each
extract is downloaded, filtered with osmium-tool to airports, railway land, ports, power plants and water and
wastewater works, assembled into polygons with pyosmium and filed into the shared tile cache (data/raw/osm_special/
tiles, the 0.4-degree grid pipeline.common.osm_special reads), then deleted, so the disk never holds more than one.
Every tile inside an extract is written, empty or not, so no build asks Overpass for it again.

    cd ~/Documents/GitHub/tax-cost && ~/Documents/GitHub/road-danger/.venv/bin/python tools/osm_extracts.py [name ...]
"""
import json, math, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

import osmium
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.common import RAW, TILE_DEG  # noqa: E402

G = "https://download.geofabrik.de/"
US = "north-america/us/"
EXTRACTS = {"new-zealand": "https://download.geofabrik.de/australia-oceania/new-zealand-latest.osm.pbf",   # every state, province and region with a place in the study
    "georgia": US + "georgia", "arizona": US + "arizona", "texas": US + "texas", "maryland": US + "maryland", "massachusetts": US + "massachusetts",
    "north-carolina": US + "north-carolina", "illinois": US + "illinois", "ohio": US + "ohio", "district-of-columbia": US + "district-of-columbia",
    "virginia": US + "virginia", "colorado": US + "colorado", "michigan": US + "michigan", "florida": US + "florida", "socal": US + "california/socal",
    "norcal": US + "california/norcal", "wisconsin": US + "wisconsin", "minnesota": US + "minnesota", "tennessee": US + "tennessee", "new-york": US + "new-york",
    "pennsylvania": US + "pennsylvania", "new-jersey": US + "new-jersey", "oregon": US + "oregon", "utah": US + "utah", "washington": US + "washington",
    "indiana": US + "indiana", "alberta": "north-america/canada/alberta", "saskatchewan": "north-america/canada/saskatchewan", "manitoba": "north-america/canada/manitoba",
    "quebec": "north-america/canada/quebec", "british-columbia": "north-america/canada/british-columbia",
    "greater-london": "europe/united-kingdom/england/greater-london", "greater-manchester": "europe/united-kingdom/england/greater-manchester",
    "merseyside": "europe/united-kingdom/england/merseyside", "west-midlands": "europe/united-kingdom/england/west-midlands",
    "west-yorkshire": "europe/united-kingdom/england/west-yorkshire", "south-yorkshire": "europe/united-kingdom/england/south-yorkshire",
    "bristol": "europe/united-kingdom/england/bristol", "somerset": "europe/united-kingdom/england/somerset", "gloucestershire": "europe/united-kingdom/england/gloucestershire",
    "denmark": "europe/denmark", "estonia": "europe/estonia", "sudeste": "south-america/brazil/sudeste", "sul": "south-america/brazil/sul"}
FILTER = ["a/aeroway=aerodrome", "a/landuse=railway,port", "a/industrial=port", "a/power=plant", "a/man_made=wastewater_plant,water_works"]
TMP = Path("/tmp/osm_extracts")


class Areas(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.wkb, self.out = osmium.geom.WKBFactory(), []

    def area(self, a):
        t = {k.k: k.v for k in a.tags}
        kind = "airport" if t.get("aeroway") else "rail" if t.get("landuse") == "railway" else "port" if "port" in (t.get("landuse"), t.get("industrial")) else "utility"
        try:
            g = shapely.from_wkb(bytes.fromhex(self.wkb.create_multipolygon(a)))
        except Exception:  # noqa: BLE001 - a broken ring
            return
        oid = f"{'way' if a.from_way() else 'relation'}/{a.orig_id()}"
        self.out.append((kind, oid, g))


def write(tiles: dict, covered: set) -> None:
    """Each tile's features merged with those already kept (by OpenStreetMap id), so extracts that share a tile at a
    border, and runs side by side, add to it rather than replace it; a covered tile with none is written empty."""
    d = RAW / "osm_special" / "tiles"
    d.mkdir(parents=True, exist_ok=True)
    for key in covered | set(tiles):
        f = d / f"{key[0]}_{key[1]}.geojson"
        old = {}
        if f.exists():
            try:
                old = {x["properties"].get("osm", str(i)): x for i, x in enumerate(json.loads(f.read_text())["features"])}
            except (ValueError, KeyError):
                old = {}
        old.update(tiles.get(key, {}))
        f.write_text(json.dumps({"type": "FeatureCollection", "features": list(old.values()), "source": "geofabrik"}))


def main(names: list[str]) -> None:
    TMP.mkdir(exist_ok=True)
    tiles, covered = defaultdict(dict), set()
    for name in names:
        t0 = time.time()
        pbf, small = TMP / f"{name}.osm.pbf", TMP / f"{name}.special.osm.pbf"
        subprocess.run(["curl", "-s", "-L", "--retry", "5", "-o", str(pbf), f"{G}{EXTRACTS[name]}-latest.osm.pbf"], check=True)
        info = subprocess.run(["osmium", "fileinfo", "-g", "header.boxes", str(pbf)], capture_output=True, text=True).stdout.strip()
        subprocess.run(["osmium", "tags-filter", str(pbf), *FILTER, "-o", str(small), "--overwrite"], check=True, capture_output=True)
        size = pbf.stat().st_size / 1e6
        pbf.unlink()
        h = Areas()
        h.apply_file(str(small), locations=True)
        small.unlink()
        for kind, oid, g in h.out:
            x0, y0, x1, y1 = g.bounds
            for iy in range(math.floor(y0 / TILE_DEG), math.floor(y1 / TILE_DEG) + 1):
                for ix in range(math.floor(x0 / TILE_DEG), math.floor(x1 / TILE_DEG) + 1):
                    tiles[(iy, ix)][oid] = {"type": "Feature", "properties": {"kind": kind, "osm": oid}, "geometry": shapely.geometry.mapping(g)}
        try:  # the extract's box, "(w,s,e,n)": every tile inside it is complete
            w, s, e, n = (float(v) for v in info.strip("() ").replace(" ", ",").split(",")[:4])
            covered |= {(iy, ix) for iy in range(math.floor(s / TILE_DEG), math.floor(n / TILE_DEG) + 1) for ix in range(math.floor(w / TILE_DEG), math.floor(e / TILE_DEG) + 1)}
        except ValueError:
            pass
        write(tiles, covered)  # each extract's tiles at once, merged with what they hold, so builds use them straight away
        tiles, covered = defaultdict(dict), set()
        print(f"{name}: {size:,.0f} MB, {len(h.out):,} special areas, {time.time() - t0:,.0f} s", flush=True)
    d = RAW / "osm_special" / "tiles"
    w = RAW / "osm_special" / "wanted.txt"
    if w.exists():
        left = sorted({t for t in w.read_text().split() if not (d / f"{t}.geojson").exists()})
        w.write_text("\n".join(left) + ("\n" if left else ""))
        print(f"tiles written: {len(covered | set(tiles)):,}; still wanted: {len(left)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(EXTRACTS))
