"""Rebuild every place into the study's own output (data/web), resumably, with both audits on: each lot's money
(TC_LOT_AUDIT, logs/rebuild/lot_audit.jsonl) and each place's land uses (TC_LANDUSE_AUDIT, logs/rebuild/landuse.jsonl).
A place that finishes is noted in logs/rebuild/done.txt and skipped on the next run; a failure is noted and the run goes on.

    cd ~/Documents/GitHub/tax-cost && ~/Documents/GitHub/road-danger/.venv/bin/python tools/rebuild_all.py [slug ...]
"""
import json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from lot_audit import PY, command  # noqa: E402  (the same slug-to-builder mapping)

OUT = ROOT / "logs" / "rebuild"


def main(slugs: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    done = set((OUT / "done.txt").read_text().split()) if (OUT / "done.txt").exists() else set()
    env = {k: v for k, v in os.environ.items() if k != "TC_WEB"}
    env |= {"TC_LOT_AUDIT": str(OUT / "lot_audit.jsonl"), "TC_LANDUSE_AUDIT": str(OUT / "landuse.jsonl")}
    ran = set()
    for slug in slugs:
        cmd = command(slug)
        if not cmd:
            print(f"{slug}: no builder found", flush=True)
            continue
        key = " ".join(cmd)
        if slug in done or key in ran:  # a builder that makes several places at once runs once
            continue
        t = time.time()
        with open(OUT / f"{slug}.log", "w") as f:
            r = subprocess.run([str(PY), "-W", "ignore", *cmd], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        ran.add(key)
        status = "ok" if r.returncode == 0 else f"FAILED ({r.returncode})"
        print(f"{slug}: {status} in {time.time() - t:,.0f}s", flush=True)
        if r.returncode == 0:
            with open(OUT / "done.txt", "a") as f:
                f.write(slug + "\n")


if __name__ == "__main__":
    places = json.loads((Path.home() / "Documents/GitHub/logan-daniels.com/src/data/tax-cost/cities.json").read_text())["cities"]
    main(sys.argv[1:] or [p["slug"] for p in places])
