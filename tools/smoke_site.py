"""Smoke test of the site's dashboard: opens /projects/tax-cost/?place=<slug> for every place in headless Chrome and
checks that its squares load and draw, the headline and the four figures read properly, the two-hectare buttons are
there and nothing throws; for a region (and London) it also picks one of its municipalities. Run after big changes.

    ~/Documents/GitHub/vancouver-land/.venv/bin/python tools/smoke_site.py [https://logan-daniels.com] > logs/smoke.log
"""
import os, json, re, subprocess, sys, time, urllib.request
from pathlib import Path
import websocket

BASE = (sys.argv[1] if len(sys.argv) > 1 else "https://logan-daniels.com").rstrip("/") + "/projects/tax-cost/"
CH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
places = json.loads((Path.home() / "Documents/GitHub/logan-daniels.com/src/data/tax-cost/cities.json").read_text())["cities"]
# SMOKE_ONLY=slug,slug checks just those places (after a change to a few of them)
if os.environ.get("SMOKE_ONLY"):
    places = [p for p in places if p["slug"] in os.environ["SMOKE_ONLY"].split(",")]
# a headless Chrome left from an interrupted run holds the port with no page: clear it first
subprocess.run(["pkill", "-f", "remote-debugging-port=9336"], check=False)
time.sleep(1)
proc = subprocess.Popen([CH, "--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--remote-debugging-port=9336",
                         "--window-size=1280,900", "--user-data-dir=/tmp/cdp-smoke", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(50):
        try:
            ws_url = next(p["webSocketDebuggerUrl"] for p in json.load(urllib.request.urlopen("http://127.0.0.1:9336/json/list")) if p["type"] == "page"); break
        except Exception:
            time.sleep(0.2)
    ws = websocket.create_connection(ws_url, timeout=120, suppress_origin=True)
    n, errs = [0], []
    def call(method, **params):
        n[0] += 1
        ws.send(json.dumps({"id": n[0], "method": method, "params": params}))
        while True:
            m = json.loads(ws.recv())
            if m.get("method") == "Runtime.exceptionThrown":
                errs.append("EXCEPTION " + json.dumps(m["params"]["exceptionDetails"].get("exception", {}).get("description", m["params"]["exceptionDetails"].get("text")))[:300])
            elif m.get("method") == "Runtime.consoleAPICalled" and m["params"]["type"] == "error":
                errs.append("ERROR " + " ".join(str(a.get("value", a.get("description", ""))) for a in m["params"]["args"])[:300])
            if m.get("id") == n[0]:
                return m.get("result", {})
    def js(expr):
        return call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True).get("result", {}).get("value")
    call("Runtime.enable"); call("Page.enable")
    call("Emulation.setDeviceMetricsOverride", width=1280, height=900, deviceScaleFactor=1, mobile=False)
    fails = 0
    for p in sorted(places, key=lambda p: p["slug"]):
        slug, errs[:] = p["slug"], []
        t0 = time.time()
        call("Page.navigate", url=f"{BASE}?place={slug}")
        head = ""
        while time.time() - t0 < 150:
            time.sleep(1)
            head = js("(document.getElementById('tcd-headline') || {}).textContent || ''") or ""
            if head and not head.startswith("Loading"):
                break
        secs = time.time() - t0
        r = js("""(() => ({ cols: Number(document.getElementById('tc-map').dataset.columns || 0), kpis: [...document.querySelectorAll('.tcd-kv')].map(e => e.textContent),
                 jumps: document.querySelectorAll('.tcd-jump').length, bars: document.querySelectorAll('.tcd-row').length, mun: (document.getElementById('tc-mun') || {}).options?.length || 0 }))()""") or {}
        problems = []
        if not re.match(r"^In .+, [\d.]+% of the land pays for the rest\.$", head): problems.append(f"headline {head!r}")
        name = next((p["name"] for p in places if p["slug"] == slug), "")
        if name and name.lower() not in head.lower():  # the page fell back to another place (a slug the live site doesn't know yet)
            problems.append(f"headline names another place than {name!r}")
        if not r.get("cols"): problems.append("no squares drawn")
        if len(r.get("kpis", [])) != 4 or not r["kpis"][0].endswith("%"): problems.append(f"figures {r.get('kpis')}")
        if r.get("jumps", 0) < 1: problems.append("no hectare buttons")
        if not r.get("bars"): problems.append("no land-use bars")
        member = ""
        if r.get("mun", 0) > 1:  # a region or London: pick its second municipality in the menu
            js("(() => { const m = document.getElementById('tc-mun'); m.selectedIndex = 1; m.dispatchEvent(new Event('change')); })()")
            time.sleep(1.5)
            member = js("document.getElementById('tcd-headline').textContent") or ""
            if not re.match(r"^In .+, [\d.]+% of the land pays for the rest\.$", member): problems.append(f"member headline {member!r}")
        problems += errs[:3]
        fails += bool(problems)
        print(f"{'FAIL' if problems else 'ok  '} {slug}: {secs:4.1f}s, {r.get('cols', 0):,} squares | {head}" + (f" | member: {member}" if member else "") + (f" | {'; '.join(problems)}" if problems else ""), flush=True)
    print(f"smoke: {len(places) - fails} of {len(places)} places pass", flush=True)
finally:
    proc.terminate()
