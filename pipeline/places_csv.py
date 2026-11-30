"""Every place's headline figures as one CSV for the site (public/data/tax-cost/places.csv): its squares and the share above
zero, each land use's tax for every dollar of services, and the density bands. Run by sync_site after density_bands."""
from __future__ import annotations

import csv
import json
from pathlib import Path

SITE = Path.home() / "Documents" / "GitHub" / "logan-daniels.com"


def main() -> None:
    cities = json.loads((SITE / "src/data/tax-cost/cities.json").read_text())["cities"]
    dens = {p["slug"]: p for p in json.loads((SITE / "src/data/tax-cost/density.json").read_text())["places"]}
    uses = [("houses", "Houses"), ("multi", "Apartments and condominiums"), ("commercial", "Commercial"), ("industrial", "Industrial"),
            ("vacant", "Vacant land"), ("public", "Exempt and public land")]
    bands = ["Under 10 homes/ha", "10 to 30 homes/ha", "30 to 100 homes/ha", "Over 100 homes/ha"]
    out = SITE / "public/data/tax-cost/places.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Place", "Country", "Kind", "Currency", "Squares (ha)", "Share of squares paying their way (%)", "Property tax counted",
                    *[f"{label}: tax per dollar of services" for _, label in uses], *[f"{b}: tax per dollar of services" for b in bands]])
        for c in sorted(cities, key=lambda c: (bool(c.get("region")), c["name"])):
            cl = c.get("classes", {})
            d = dens.get(c["slug"], {}).get("bands", [])
            w.writerow([c["name"], c.get("country", ""), "Region" if c.get("region") else "City", c.get("currency", ""), c.get("cells", ""),
                        round(100 * c["cells_surplus"] / c["cells"], 1) if c.get("cells") else "", round(c.get("tax_total", 0)),
                        *[("" if cl.get(k, {}).get("ratio") is None else round(cl[k]["ratio"], 3)) for k, _ in uses],
                        *[("" if i >= len(d) or d[i].get("ratio") is None or d[i].get("squares", 0) < 30 else round(d[i]["ratio"], 3)) for i in range(4)]])
    print(f"places.csv: {len(cities)} places")


if __name__ == "__main__":
    main()
