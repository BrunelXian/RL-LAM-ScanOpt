"""Rasterize the actual standalone SVG with Chromium's embedded-font support."""
import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import urlopen

import websocket


def preview(svg, canvas):
    executable = os.environ.get("PARAINK_BROWSER", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        proc = subprocess.Popen([executable, "--headless", "--disable-gpu", "--no-first-run",
                                 "--disable-extensions", "--remote-debugging-port=0",
                                 "--user-data-dir="+tmp, "about:blank"], stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        try:
            active = Path(tmp) / "DevToolsActivePort"
            for _ in range(200):
                if active.exists() and active.stat().st_size:
                    break
                time.sleep(0.1)
            port = active.read_text().splitlines()[0]
            with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=10) as result:
                tab = next(page for page in json.load(result) if page["type"] == "page")
            ws = websocket.create_connection(tab["webSocketDebuggerUrl"], suppress_origin=True, timeout=15)
            seq = 0

            def call(method, **params):
                nonlocal seq
                seq += 1
                ws.send(json.dumps(dict(id=seq, method=method, params=params)))
                while True:
                    packet = json.loads(ws.recv())
                    if packet.get("id") == seq:
                        if "error" in packet:
                            raise RuntimeError(packet["error"])
                        return packet["result"]

            call("Emulation.setDeviceMetricsOverride", width=canvas["width"], height=canvas["height"],
                 deviceScaleFactor=1, mobile=False)
            call("Page.navigate", url=svg.as_uri())
            for _ in range(120):
                result = call("Runtime.evaluate", expression="document.documentElement.tagName")
                if result["result"].get("value") == "svg":
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("SVG did not open")
            call("Runtime.evaluate", expression="document.documentElement.getBoundingClientRect(); document.fonts.ready", awaitPromise=True)
            call("DOM.enable")
            call("CSS.enable")
            root = call("DOM.getDocument")["root"]["nodeId"]
            nodes = call("DOM.querySelectorAll", nodeId=root, selector="text")["nodeIds"]
            used = set()
            for node in nodes:
                fonts = call("CSS.getPlatformFontsForNode", nodeId=node)["fonts"]
                if not fonts or not all(f["isCustomFont"] for f in fonts):
                    raise RuntimeError(f"Unexpected glyph substitution at node {node}: {fonts}")
                used.update(f["familyName"] for f in fonts)
            print(svg.parent.name, sorted(used))
            result = call("Page.captureScreenshot", format="png", fromSurface=True)
            svg.with_name("preview.png").write_bytes(base64.b64decode(result["data"]))
            ws.close()
        finally:
            proc.terminate()
            proc.wait(timeout=15)
