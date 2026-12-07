"""Fill the gaps in the cached OpenStreetMap special land (data/raw/osm_special): every tile a build recorded as
skipped (the public Overpass servers rate-limit a busy machine) is fetched again, slowly, one request at a time with a
long pause, and added to its box's cache. Run it when the builds are done, then rebuild the places it reports.

    cd ~/Documents/GitHub/tax-cost && ~/Documents/GitHub/road-danger/.venv/bin/python tools/osm_prefetch.py [pause_seconds]
"""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.common import RAW, osm_tile  # noqa: E402

PAUSE = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0


def main() -> None:
    files = sorted((RAW / "osm_special").glob("*.geojson"))
    gaps = [(f, d) for f in files if (d := json.loads(f.read_text())).get("skipped_tiles")]
    print(f"{sum(len(d['skipped_tiles']) for _, d in gaps)} tiles to fetch in {len(gaps)} boxes, {PAUSE:.0f} s apart", flush=True)
    for f, d in gaps:
        left = []
        for bb in d["skipped_tiles"]:
            feats = osm_tile(bb, pause=PAUSE, tries=6)
            if feats is None:
                left.append(bb)
                print(f"  {f.name} {bb}: still no answer", flush=True)
            else:
                d["features"] += feats
                print(f"  {f.name} {bb}: {len(feats)} areas", flush=True)
            time.sleep(PAUSE)
        d["skipped_tiles"] = left
        f.write_text(json.dumps(d))
    print("done", flush=True)


if __name__ == "__main__":
    main()
