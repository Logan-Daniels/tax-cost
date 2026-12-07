"""Data-quality audit of every place's map, for after each rebuild (sync_site runs it): two signs of builder problems
the study has hit and fixed before.

1. Land drawn more than once. Each square's p is the share of it covered by lots, in %. Lots don't overlap, so a
   square far beyond 100% has the same land drawn several times (condominium units each carrying their complex's lot,
   parcels stacked over the same ground), which charges that land's area-spread costs once per copy. Rolls given as
   points, each drawn as a square of its own land area, overlap naturally where big lots sit close together, so they
   get a higher limit.
2. Outlying costs. Squares charged more than ten times the place's median square, tested in the cities only: a
   region's rural members have farmland medians, so every village there would be flagged.

A place is flagged when squares past the coverage limit carry more than 0.1% of its costs or, for a city, when outlying squares carry more
than 1% of its costs. Writes data/web/audit.json; exits 1 if any place is flagged.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.audit [slug ...]
"""
from __future__ import annotations

import json
import statistics as st
import sys

from .common import WEB

MAX_COVER, MAX_COVER_POINTS = 600, 1200  # %, the worst square's lot coverage: outlines, rolls of points
MAX_OUTLIER_SHARE = 1.0  # % of a city's costs in squares over ten times its median
MIN_STACK_SHARE = 0.1  # % of a place's costs in squares over the coverage limit, below which stacking is immaterial (a few public squares)
POINTS = {"quebec", "laval", "longueuil", "gatineau", "sherbrooke", "trois-rivieres", "saguenay", "greater-montreal", "greater-quebec", "greater-baltimore",
          "greater-washington", "edmonton", "greater-edmonton", "porto-alegre"}  # places drawn wholly or partly from rolls of points


def audit(slug: str) -> dict:
    s = json.loads((WEB / slug / "summary.json").read_text())
    P = [f["properties"] for f in json.loads((WEB / slug / "grid.geojson").read_text())["features"]]
    cover = [p.get("p") or 0 for p in P]
    worst = max(cover, default=0)
    costs = [p["c"] for p in P if p["c"] > 0]
    # the median built-up square (mostly homes or business): a city whose limits take in farms and forest, like
    # Saguenay's, has a rural median square, against which every downtown square would look outlying
    built = [p["c"] for p in P if p["c"] > 0 and p.get("u") in ("h", "m", "r", "c", "i")]
    share = None
    if not s.get("region") and costs:
        med = st.median(built or costs)
        share = 100 * sum(c for c in costs if c > 10 * med) / sum(costs)
    limit = MAX_COVER_POINTS if slug in POINTS else MAX_COVER
    total = sum(costs) or 1
    stack = 100 * sum(p["c"] for p in P if (p.get("p") or 0) > limit and p["c"] > 0) / total
    negative = sum(1 for p in P if (p.get("t") or 0) < 0 or (p.get("c") or 0) < 0)  # no square can pay or cost less than nothing
    flags = ([f"{negative:,} squares with negative tax or cost"] if negative else []) + \
            ([f"squares over {limit}% covered carry {stack:.2f}% of its costs (worst {worst}%)"] if stack > MIN_STACK_SHARE else []) + \
            ([f"outlying squares carry {share:.1f}% of its costs"] if share is not None and share > MAX_OUTLIER_SHARE else [])
    return {"slug": slug, "squares": len(P), "over_150": sum(c > 150 for c in cover), "worst_cover": worst, "stacked_cost_pct": round(stack, 3),
            "outlying_cost_pct": None if share is None else round(share, 2), "flags": flags}


def main(slugs: list[str] | None = None) -> int:
    places = [d.name for d in sorted(WEB.iterdir()) if (d / "summary.json").exists() and (not slugs or d.name in slugs)]
    rows = []
    for slug in places:
        r = audit(slug)
        rows.append(r)
        out = "" if r["outlying_cost_pct"] is None else f", outlying {r['outlying_cost_pct']:.2f}% of costs"
        print(f"{'FLAG ' if r['flags'] else '     '}{slug}: worst square {r['worst_cover']}% covered, {r['over_150']:,} over 150%{out}"
              + (f"  <- {'; '.join(r['flags'])}" if r["flags"] else ""), flush=True)
    if not slugs:
        (WEB / "audit.json").write_text(json.dumps(rows, indent=1))
    flagged = [r for r in rows if r["flags"]]
    print(f"audit: {len(flagged)} of {len(rows)} places flagged")
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
