"""Rebuild every place into a scratch folder with each lot's money checked (pipeline.common.grid writes a line per call
to logs/lot_audit.jsonl), then report: negative or missing tax, cost, value or land, and the largest lot's share.

    cd ~/Documents/GitHub/tax-cost && ~/Documents/GitHub/road-danger/.venv/bin/python tools/lot_audit.py [slug ...]
"""
import json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = Path.home() / "Documents/GitHub/road-danger/.venv/bin/python"
SCRATCH, LOG, OUT = Path("/tmp/tc-audit-web"), ROOT / "logs" / "lot_audit.jsonl", ROOT / "logs" / "lot_audit"
ALIAS = {"new-york-city": "nyc", "los-angeles": "la", "san-francisco": "sf", "greater-los-angeles": "greater_la", "washington-dc": "dc"}


def command(slug: str) -> list[str] | None:
    sys.path.insert(0, str(ROOT))
    from pipeline.cities import england, quebec, quebec_regions
    if slug in quebec.CITIES:
        return ["-m", "pipeline.cities.quebec", slug]
    if slug in getattr(quebec_regions, "REGIONS", {}) or slug in ("greater-montreal", "greater-quebec"):
        return ["-m", "pipeline.cities.quebec_regions", slug]
    if slug in getattr(england, "REGIONS", {}):
        return ["-m", "pipeline.cities.england", slug]
    mod = ALIAS.get(slug, slug.replace("-", "_"))
    for m in (mod, "greater_" + mod.removeprefix("greater_"), mod.replace("tampa_bay", "greater_tampa_bay")):
        if (ROOT / "pipeline" / "cities" / f"{m}.py").exists():
            return ["-m", f"pipeline.cities.{m}"]
    return None


def main(slugs: list[str]) -> None:
    SCRATCH.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
    env = {**os.environ, "TC_WEB": str(SCRATCH), "TC_LOT_AUDIT": str(LOG)}
    for slug in slugs:
        cmd = command(slug)
        if not cmd:
            print(f"{slug}: no builder found", flush=True); continue
        t = time.time()
        with open(OUT / f"{slug}.log", "w") as f:
            r = subprocess.run([str(PY), "-W", "ignore", *cmd], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        warn = sum("WARNING:" in line for line in open(OUT / f"{slug}.log"))  # the pipeline's own warnings ('WARNING: ...'), not libraries' noise
        print(f"{slug}: {' '.join(cmd[1:])} exit {r.returncode} in {(time.time() - t) / 60:.1f} min, {warn} warnings", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(d.name for d in (ROOT / "data" / "web").iterdir() if d.is_dir()))
