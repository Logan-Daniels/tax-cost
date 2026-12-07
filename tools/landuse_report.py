"""The land-use audit's report: for every place, what moved where and how its land uses' tax for every dollar of
services changed, the published figures (the site's cities.json as pushed) against the rebuilt ones (data/web), with
the audit's flags (logs/rebuild/landuse.jsonl). Writes logs/landuse_report.md and logs/landuse_report.json.

    cd ~/Documents/GitHub/tax-cost && ~/Documents/GitHub/road-danger/.venv/bin/python tools/landuse_report.py
"""
import json, subprocess, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.common import WEB  # noqa: E402
from pipeline.sync_site import classes  # noqa: E402

SITE = Path.home() / "Documents/GitHub/logan-daniels.com"


def published() -> dict:
    raw = subprocess.run(["git", "-C", str(SITE), "show", "origin/main:src/data/tax-cost/cities.json"], capture_output=True, text=True, check=True).stdout
    return {c["slug"]: c for c in json.loads(raw)["cities"]}


def audits() -> dict:
    by = defaultdict(list)
    f = ROOT / "logs" / "rebuild" / "landuse.jsonl"
    for line in (f.read_text().splitlines() if f.exists() else []):
        r = json.loads(line)
        by[(r["module"], r.get("argv", ""))].append(r)
    return by


def main() -> None:
    old, aud, rows = published(), audits(), []
    for d in sorted(p for p in WEB.iterdir() if (p / "summary.json").exists()):
        s = json.loads((d / "summary.json").read_text())
        new = classes(s["groups"])
        o = old.get(s["slug"], {}).get("classes", {})
        ratio = lambda c, k: (c.get(k) or {}).get("ratio")  # noqa: E731
        rec = {"slug": s["slug"], "name": s["name"], "share_old": (old.get(s["slug"], {}).get("cells_surplus") or 0) / max(old.get(s["slug"], {}).get("cells") or 1, 1),
               "share_new": s["cells_surplus"] / max(s["cells"], 1)}
        for k in ("houses", "multi", "commercial", "industrial"):
            rec[k] = [ratio(o, k), ratio(new, k)]
        rec["other_ha"] = [(o.get("other") or {}).get("lot_ha"), (new.get("other") or {}).get("lot_ha")]
        rec["subs"] = {k: list((v.get("subs") or {}).keys()) for k, v in new.items() if v.get("subs")}
        rows.append(rec)
    moved = []
    for (mod, argv), rs in aud.items():
        m = defaultdict(float)
        for r in rs:
            x = r["moved_to_other"]
            m["moved_ha"] += x.get("moved_ha", 0)
            m["osm"] += x.get("by_osm", 0) or 0
            m["open_ha"] += (x.get("open_land") or {}).get("ha", 0)
            m["lowtax_ha"] += (x.get("large_low_tax") or {}).get("ha", 0)
        big = [b for r in rs for b in r["over_100ha_in_built_groups"]][:6]
        moved.append({"module": mod, "argv": argv, **m, "large_kept": big})
    (ROOT / "logs" / "landuse_report.json").write_text(json.dumps({"places": rows, "moved": moved}, indent=1))
    f = lambda v: "–" if v is None else f"{v:.2f}"  # noqa: E731
    lines = ["# Land-use audit: what changed", "", "| Place | Land paying | Houses | Apartments | Commercial | Industrial | Transport, utilities and other (ha) |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['share_old']:.0%} → {r['share_new']:.0%} | {f(r['houses'][0])} → {f(r['houses'][1])} | {f(r['multi'][0])} → {f(r['multi'][1])} | "
                     f"{f(r['commercial'][0])} → {f(r['commercial'][1])} | {f(r['industrial'][0])} → {f(r['industrial'][1])} | {r['other_ha'][0] or 0:,.0f} → {r['other_ha'][1] or 0:,.0f} |")
    lines += ["", "## Moved and kept, by builder", ""]
    for m in sorted(moved, key=lambda x: -x["moved_ha"]):
        lines.append(f"- {m['module']} {m['argv']}: {m['moved_ha']:,.0f} ha to transport and utilities ({m['osm']:.0f} lots found on OpenStreetMap), "
                     f"{m['open_ha']:,.0f} ha of golf courses and cemeteries, {m['lowtax_ha']:,.0f} ha of mostly exempt lease sites; large lots kept on the roll's word: {m['large_kept'] or 'none'}")
    (ROOT / "logs" / "landuse_report.md").write_text("\n".join(lines) + "\n")
    print(f"report: {len(rows)} places, {len(moved)} builder runs")


if __name__ == "__main__":
    main()
