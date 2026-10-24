"""Greater Baltimore: each jurisdiction's fiscal 2024 revenues and spending by function, from the Department of
Legislative Services' Local Government Finances in Maryland, FY 2024 (section 2, one page per county, built from the
counties' uniform financial reports). The page's numbers are placed by their x position into its columns: the
county's governmental operations (operating), governmental operations (capital) and enterprise operations, the county
total, then the boards (education, community college, health, library) and the grand total. Spending here is the
governmental operating column: capital, the enterprise funds (water and sewer, paid for by their bills) and the boards
are left out, as the other cities' operating budgets leave them out. Property tax is "Taxes - Local - Property".

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.cities.md_lgf
"""
from __future__ import annotations

import json
import re

import pymupdf

from ..common import RAW

DIR = RAW / "maryland"
PAGES = {"Anne Arundel": 45, "Baltimore City": 46, "Baltimore County": 47, "Carroll": 50, "Harford": 56, "Howard": 57, "Queen Anne's": 61,
         "Montgomery": 59, "Prince George's": 60}
COLUMNS = [("op", 190, 250), ("cap", 250, 300), ("ep", 300, 350), ("county", 350, 400), ("boe", 400, 460), ("cc", 460, 510), ("health", 510, 555),
           ("library", 555, 605), ("total", 605, 655)]
WAYS = {"streets": ["Transportation", "Sewer/Solid Waste/Water", "Other (Public Works)"],
        "every_lot": ["Parks, Recreation, & Culture", "Natural Resources", "Principal", "Interest"],
        "taxed_lot": ["General Government", "Police", "Fire", "Corrections", "Other (Public Safety)", "Social Services", "Community Dev. & Pub. Housing",
                      "Economic Dev. & Opportunity", "Miscellaneous", "Intergovernmental"]}
NUM = re.compile(r"^\(?[\d,]+\)?$")


def columns(words) -> list[float]:
    """The page's columns, found from its numbers: they are right-aligned, so their right edges cluster; pages differ
    (Montgomery's and Prince George's add the parks commission, the water authority and transit)."""
    edges = sorted(w[2] for w in words if NUM.match(w[4]) and len(w[4]) >= 5)
    centres, group = [], []
    for e in edges:
        if group and e - group[-1] > 12:
            centres.append(sum(group) / len(group)); group = []
        group.append(e)
    if group:
        centres.append(sum(group) / len(group))
    return centres


def rows(page) -> list[tuple[str, dict[str, float]]]:
    """Each line of the page as (label, {column: amount}) for the first four columns (governmental operating,
    governmental capital, enterprise, county total); 'Other' takes its section's name."""
    words = page.get_text("words")
    cols = columns(words)
    names = ["op", "cap", "ep", "county"]
    lines: dict[int, list] = {}
    for w in words:
        lines.setdefault(round(w[1] / 3), []).append(w)
    out, section = [], ""
    for _, ws in sorted(lines.items()):
        ws = sorted(ws, key=lambda w: w[0])
        label = " ".join(w[4] for w in ws if not NUM.match(w[4]) and not w[4].endswith("%"))
        vals = {}
        for w in ws:
            if NUM.match(w[4]) and cols:
                c = min(range(len(cols)), key=lambda k: abs(cols[k] - w[2]))
                if c < len(names) and abs(cols[c] - w[2]) < 15:
                    v = float(w[4].strip("()").replace(",", ""))
                    vals[names[c]] = -v if w[4].startswith("(") else v
        if label in ("Public Safety", "Public Works", "Debt Service"):
            section = label
        if label == "Other" and section:
            label = f"Other ({section})"
        out.append((label, vals))
    return out


def main() -> None:
    d = pymupdf.open(DIR / "lgf_fy2024.pdf")
    out = {}
    for name, p in PAGES.items():
        rs = rows(d[p - 1])
        i = next(k for k, (lab, _) in enumerate(rs) if lab.startswith("Expenditures by Function"))
        exp = {lab: v.get("op", 0) for lab, v in rs[i + 1:] if lab and not lab.startswith("Total")}
        prop = next((v for lab, v in rs[:i] if lab.startswith("Taxes - Local - Property")), {})
        c = {w: sum(exp.get(x, 0) for x in xs) for w, xs in WAYS.items()}
        c["property_tax"] = prop.get("op", 0) + prop.get("cap", 0)
        c["lines"] = exp
        out[name] = c
        print(f"  {name:16s} property tax ${c['property_tax'] / 1e6:8.1f}M | streets ${c['streets'] / 1e6:7.1f}M, all lots ${c['every_lot'] / 1e6:7.1f}M, "
              f"taxed lots ${c['taxed_lot'] / 1e6:8.1f}M")
    (DIR / "lgf_summary_2024.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
