"""Fetch, slowly, the OpenStreetMap special-land tiles that builds wanted but the servers refused (wanted.txt in
data/raw/osm_special): one request at a time with a long pause, each tile kept in tiles/ once fetched. Prints how many
are still missing; run the builds that noted them again afterwards.

    cd ~/Documents/GitHub/tax-cost && ~/Documents/GitHub/road-danger/.venv/bin/python tools/osm_prefetch.py [pause_seconds]
"""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.common import RAW, TILE_DEG, osm_tile  # noqa: E402

PAUSE = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0


def main() -> None:
    w = RAW / "osm_special" / "wanted.txt"
    d = RAW / "osm_special" / "tiles"
    want = sorted({t for t in (w.read_text().split() if w.exists() else []) if not (d / f"{t}.geojson").exists()})
    print(f"{len(want)} tiles to fetch, {PAUSE:.0f} s apart", flush=True)
    left = []
    for t in want:
        iy, ix = (int(v) for v in t.split("_"))
        bb = f"{iy * TILE_DEG:.4f},{ix * TILE_DEG:.4f},{(iy + 1) * TILE_DEG:.4f},{(ix + 1) * TILE_DEG:.4f}"
        feats = osm_tile(bb, pause=PAUSE, tries=6)
        if feats is None:
            left.append(t)
            print(f"  {t}: still refused", flush=True)
        else:
            (d / f"{t}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
            print(f"  {t}: {len(feats)} areas", flush=True)
        time.sleep(PAUSE)
    w.write_text("\n".join(left) + ("\n" if left else ""))
    print(f"done: {len(left)} still missing", flush=True)


if __name__ == "__main__":
    main()
