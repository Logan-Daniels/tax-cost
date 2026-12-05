"""Facts about the pipeline itself for the site's "How I built it" section: how many place builders it has and how
many lines of Python, counted from the code (non-blank lines), so the page never carries a hand-typed figure.
Written to src/data/tax-cost/build.json; run by sync_site.py.

    ~/Documents/GitHub/road-danger/.venv/bin/python -m pipeline.site_facts
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = Path.home() / "Documents" / "GitHub" / "logan-daniels.com" / "src" / "data" / "tax-cost" / "build.json"


def main() -> None:
    files = sorted(HERE.rglob("*.py"))
    lines = sum(sum(1 for l in f.read_text().splitlines() if l.strip()) for f in files)
    builders = sum(1 for f in (HERE / "cities").glob("*.py") if "def build(" in f.read_text())
    facts = {"python_lines": lines, "modules": len(files), "builders": builders}
    SITE.write_text(json.dumps(facts, indent=1) + "\n")
    print(f"site facts: {facts}")


if __name__ == "__main__":
    main()
