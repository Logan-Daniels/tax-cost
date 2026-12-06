"""The study's printable edition: prints the project page (its print styles hide the site's chrome and the dashboard and
add a cover) to an A4 PDF with page numbers, every collapsed table opened, in the light colour scheme.

    ~/Documents/GitHub/vancouver-land/.venv/bin/python tools/methods_pdf.py [http://localhost:4322] [out.pdf]
Writes the site's public/files/tax-cost-methods.pdf by default; rebuild and deploy the site afterwards.
"""
import base64, json, subprocess, sys, time, urllib.request
from pathlib import Path
import websocket

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:4322").rstrip("/") + "/projects/tax-cost/"

# print nothing unless the study page answers: with the preview server down, the browser would print its error page
# into the PDF (run 174 shipped a 0.1 MB one before this check)
try:
    import urllib.request
    with urllib.request.urlopen(BASE, timeout=15) as r:
        if r.status != 200 or b"Who pays for the city?" not in r.read():
            raise RuntimeError(f"status {r.status}")
except Exception as e:  # noqa: BLE001
    sys.exit(f"methods_pdf: {BASE} isn't serving the study page ({e}); start the preview (npx astro preview --port 4322) and try again")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else Path.home() / "Documents/GitHub/logan-daniels.com/public/files/tax-cost-methods.pdf")
CH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
subprocess.run(["pkill", "-f", "remote-debugging-port=9341"]); time.sleep(1)
proc = subprocess.Popen([CH, "--headless=new", "--remote-debugging-port=9341", "--user-data-dir=/tmp/cdp-print", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    ws_url = None
    for _ in range(100):
        try: ws_url = next(p["webSocketDebuggerUrl"] for p in json.load(urllib.request.urlopen("http://127.0.0.1:9341/json/list")) if p["type"] == "page"); break
        except Exception: time.sleep(0.2)
    ws = websocket.create_connection(ws_url, timeout=300, suppress_origin=True); n = [0]
    def call(m, **p):
        n[0] += 1; ws.send(json.dumps({"id": n[0], "method": m, "params": p}))
        while True:
            r = json.loads(ws.recv())
            if r.get("id") == n[0]: return r.get("result", {})
    call("Page.enable"); call("Runtime.enable")
    call("Emulation.setEmulatedMedia", media="print", features=[{"name": "prefers-color-scheme", "value": "light"}])
    call("Page.navigate", url=BASE); time.sleep(8)
    call("Runtime.evaluate", expression="document.querySelectorAll('details').forEach((d) => { d.open = true; }); document.fonts.ready.then(() => true)", awaitPromise=True)
    time.sleep(2)
    foot = ('<div style="font: 7px -apple-system, Helvetica, Arial, sans-serif; color: #666; width: 100%; padding: 0 12mm; display: flex; justify-content: space-between;">'
            '<span>Who pays for the city? Logan Daniels, logan-daniels.com/projects/tax-cost</span><span><span class="pageNumber"></span> of <span class="totalPages"></span></span></div>')
    pdf = call("Page.printToPDF", paperWidth=8.27, paperHeight=11.69, marginTop=0.55, marginBottom=0.65, marginLeft=0.6, marginRight=0.6,
               printBackground=True, displayHeaderFooter=True, headerTemplate="<span></span>", footerTemplate=foot, preferCSSPageSize=False)
    OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_bytes(base64.b64decode(pdf["data"]))
    print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")
finally:
    proc.terminate()
