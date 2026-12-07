"""The lot audit's findings, one row per place (from logs/lot_audit.jsonl and logs/lot_audit_run.log).

    cd ~/Documents/GitHub/tax-cost && python3 tools/lot_audit_report.py
"""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
runs = {}
for line in open(ROOT / "logs" / "lot_audit_run.log"):
    m = re.match(r"([\w-]+): (\S+(?: \S+)?) exit (\d+) in ([\d.]+) min, (\d+) warnings", line)
    if m:
        runs[m.group(1)] = {"cmd": m.group(2), "exit": int(m.group(3)), "min": float(m.group(4)), "warnings": int(m.group(5))}
recs = [json.loads(line) for line in open(ROOT / "logs" / "lot_audit.jsonl")]
flags, total = [], 0
print(f"{'place':22s} {'exit':>4s} {'lots':>10s} {'neg tax':>8s} {'nan tax':>8s} {'neg cost':>8s} {'nan cost':>8s} {'neg value':>9s} {'biggest lot':>11s}")
for slug, r in runs.items():
    module, arg = r["cmd"].split(" ")[0].split(".")[-1], (r["cmd"].split(" ")[1] if " " in r["cmd"] else "")
    mine = [x for x in recs if x["module"] == module and (x["run"] == arg)]
    lots = sum(x["lots"] for x in mine)
    g = lambda c, k: sum(x.get(c, {}).get(k, 0) for x in mine)  # noqa: E731
    big = max((x.get("tax", {}).get("max_share", 0) for x in mine), default=0)
    row = (g("tax", "neg"), g("tax", "nan") + g("tax", "inf"), g("cost", "neg"), g("cost", "nan") + g("cost", "inf"), g("value", "neg") + g("land", "neg"))
    print(f"{slug:22s} {r['exit']:4d} {lots:10,d} {row[0]:8,d} {row[1]:8,d} {row[2]:8,d} {row[3]:8,d} {row[4]:9,d} {big * 100:10.2f}%")
    total += lots
    if r["exit"] or any(row) or r["warnings"] or big > 0.05 or not mine:
        flags.append(f"{slug}: exit {r['exit']}, warnings {r['warnings']}, negative/missing {row}, largest lot {big * 100:.1f}% of the tax{'' if mine else ', NO lot records'}")
print(f"\n{len(runs)} places rebuilt, {total:,} lots checked; {len(flags)} to look at:")
print("\n".join("  " + f for f in flags) or "  none")
