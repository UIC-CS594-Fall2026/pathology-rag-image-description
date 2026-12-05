"""Offline test: manual notebook shutdown, localhost-only notebook checks, separate stand-in token, endpoint binding.

Usage:  python app/tests/test_binding.py      exits 1 on any failed check
Notebook cells run with stubs (no Colab, no cloudflared, no tunnel). Describe runs on synthetic fixtures with a fake
G1 transport; reconnects happen from a second thread while a Describe is in flight. Real loopback stand-in for tokens.
"""

import contextlib
import io
import json
import os
import re
import sys
import tempfile
import threading
import types
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "backend"), HERE]
import g1_client as GC
import server as SV
import standin_g1 as SI
from fastapi.testclient import TestClient
from test_live_guard import APPROVED, DEV_TOKEN, TOKEN, FakeEnc, FakeLib, frozen_health, good_reply, records, synthetic_image

NB = "app/gpu/g1_colab.ipynb"
B = "http://127.0.0.1:8699"  # a fake loopback stand-in (never opened; the fake transport answers)


# notebook cells with stubs
def cell(nb, heading):
    cells = nb["cells"]
    i = next(j for j, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith(heading))
    return "".join(cells[i + 1]["source"])


def notebook_checks(bad, rows):
    nb = json.load(open(NB, encoding="utf-8"))
    tmp = tempfile.mkdtemp(prefix="app1_nb_")
    log = os.path.join(tmp, "g1_server.log")
    open(log, "w").write('{"event": "ready"}\n')
    calls = []

    def fake_run(args, **kw):
        calls.append(("run", args))
        return types.SimpleNamespace(stdout="", returncode=0)

    class FakePopen:
        def __init__(self, args, **kw):
            calls.append(("Popen", args))
            open(os.path.join(tmp, "cloudflared.log"), "a").write("INF | https://fixture-words.trycloudflare.com |\n")

    sub = types.SimpleNamespace(run=fake_run, Popen=FakePopen, STDOUT=-2)
    health_urls = []

    def fake_health(url, token, timeout=10):
        health_urls.append(url)
        return {"status": "ready", "requests": 0, "uptime_seconds": 1,
                "config": {"repo": "r", "revision": "0" * 40, "prompt": "C1"}}

    def ns(**over):
        n = {"subprocess": sub, "os": os, "re": re, "time": types.SimpleNamespace(sleep=lambda s: None), "hashlib": __import__("hashlib"),
             "APP": tmp, "PORT": 8601, "SERVER_LOG": log, "TUNNEL_LOG": os.path.join(tmp, "cloudflared.log"),
             "CLOUDFLARED": ("2024.12.2", "https://example.invalid/cloudflared"), "run": lambda cmd, **kw: calls.append(("shell", cmd)),
             "health": fake_health, "TOKEN": "notebook-token-fixture", "PUBLIC": "https://fixture-words.trycloudflare.com"}
        n.update(over)
        return n

    def execute(src, n):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(src, "<cell>", "exec"), n)
        return out.getvalue()

    stop = cell(nb, "## 6.")
    calls.clear()
    out = execute(stop, ns())  # as under Run all: the cell's own CONFIRM_STOP = False
    rows.append(("notebook", "section 6 under Run all", f"{len(calls)} process calls", out.strip()[:60]))
    if calls or "skipped" not in out:
        bad.append(f"section 6 acted under Run all: {calls}")
    calls.clear()
    execute(stop.replace("CONFIRM_STOP = False", "CONFIRM_STOP = True", 1), ns())
    killed = [a for k, a in calls if k == "run" and a[:1] == ["pkill"]]
    rows.append(("notebook", "section 6 with CONFIRM_STOP = True", f"{len(killed)} pkill calls", ""))
    names = {a[-1] for a in killed}
    if not {"cloudflared-", "g1_server.py"} <= names:
        bad.append(f"manual stop did not stop both the tunnel and the server: {calls}")

    health_urls.clear()
    execute(cell(nb, "## 5."), ns())
    rows.append(("notebook", "section 5 health", f"urls {health_urls}", ""))
    if health_urls != ["http://127.0.0.1:8601"]:
        bad.append(f"section 5 checked {health_urls}")

    tunnel = cell(nb, "## 4.")
    exe = os.path.join(tmp, "cloudflared-2024.12.2")
    open(exe, "wb").write(b"fixture binary")
    health_urls.clear()
    calls.clear()
    n = ns(ENABLE_TUNNEL=True)
    n.pop("TOKEN")  # the tunnel cell must not need the token at all
    out = execute(tunnel, n)
    rows.append(("notebook", "section 4 tunnel on (stubs)", f"health calls {len(health_urls)}", n.get("PUBLIC")))
    uses_g1_token = re.search(r"\bTOKEN\b", tunnel) is not None  # the G1 bearer token variable; NGROK_AUTHTOKEN is ngrok's own
    if health_urls or uses_g1_token or n.get("PUBLIC") != "https://fixture-words.trycloudflare.com" or not any(k == "Popen" for k, _ in calls):
        bad.append(f"section 4: health {health_urls}, token referenced {uses_g1_token}, url {n.get('PUBLIC')}")
    calls.clear()
    execute(tunnel, ns(ENABLE_TUNNEL=False))
    rows.append(("notebook", "section 4 tunnel off", f"{len(calls)} process calls", ""))
    if calls:
        bad.append("section 4 started something with the tunnel off")
    full = json.dumps(nb)
    if "\u2014" in full or "\u2013" in full:
        bad.append("long dash in the notebook")


# endpoint binding during Describe
class Transport:
    """Fake G1 servers keyed by origin; can pause a request until the test releases it. Records origin, path, token."""

    def __init__(self):
        self.calls, self.handlers, self.pause = [], {}, None
        self.lock = threading.Lock()

    def __call__(self, method, url, headers, body, timeout):
        origin, path = re.match(r"^(https?://[^/]+)(/.*)$", url).groups()
        tok = headers["Authorization"].split(" ", 1)[1]
        with self.lock:
            self.calls.append({"origin": origin, "path": path, "token": "live" if tok == TOKEN else "dev" if tok == DEV_TOKEN else "other"})
        p = self.pause
        if p and p["origin"] == origin and p["path"] == path and not p["entered"].is_set():
            p["entered"].set()
            p["release"].wait(10)
        req = json.loads(body) if body else None
        return self.handlers[origin][path](req)

    def count(self, origin, path):
        return sum(c["origin"] == origin and c["path"] == path for c in self.calls)


def standin_reply(req):
    import base64
    import hashlib
    return 200, {"request_id": req["request_id"], "backend": "standin", "config": {"generator": "STAND-IN"}, "description": "[STAND-IN, NOT LLaVA-Med] fixture",
                 "tokens": 0, "stop": "standin", "seconds": 0, "prompt_md5": "standin",
                 "image_md5": hashlib.md5(base64.b64decode(req["image_b64"])).hexdigest()}


def in_flight(c, t, pause_origin, pause_path, switch_to, img):
    """Start a Describe; when it reaches the paused request, reconnect to switch_to (None = disconnect); then release."""
    t.pause = {"origin": pause_origin, "path": pause_path, "entered": threading.Event(), "release": threading.Event()}
    res = {}
    th = threading.Thread(target=lambda: res.update(r=c.post("/api/describe", json={"filename": "s.png", "image_b64": img}).json()))
    th.start()
    if not t.pause["entered"].wait(10):
        raise RuntimeError("describe never reached the paused request")
    after = c.post("/api/g1/connect", json={"url": switch_to or ""}).json()
    t.pause["release"].set()
    th.join(20)
    t.pause = None
    return res["r"], after


def binding_checks(bad, rows):
    t = Transport()
    tmp = tempfile.mkdtemp(prefix="app1_bind_")
    SV.DATA = tmp
    SV.OBJ.update(lib=FakeLib(), enc=FakeEnc())
    SV.STATE.update(library="ready", encoders="ready")
    SV.G1 = GC.G1Client(approved_origin=APPROVED, transport=t, token_readers={"live": lambda: TOKEN, "standin": lambda: DEV_TOKEN})
    c = TestClient(SV.app)
    img = synthetic_image()
    t.handlers = {APPROVED: {"/health": lambda r: frozen_health(), "/generate": lambda r: good_reply(r)},
                  B: {"/health": lambda r: (200, {"status": "ready", "backend": "standin", "config": {}}), "/generate": standin_reply}}

    cases = [("live A, reconnect to stand-in B during generate", APPROVED, "/generate", B, None, ("ok", "live")),
             ("live A, reconnect to stand-in B between preflight and send", APPROVED, "/health", B, None, ("ok", "live")),
             ("live A, disconnect during generate", APPROVED, "/generate", None, None, ("ok", "live")),
             ("live A replies like a stand-in after reconnect to B", APPROVED, "/generate", B,
              lambda r: good_reply(r, backend="standin"), ("rejected", "none")),
             ("stand-in B, reconnect to live A during generate", B, "/generate", APPROVED, None, ("ok", "standin"))]
    for name, start, path, switch, reply, want in cases:
        c.post("/api/g1/connect", json={"url": start})
        saved = t.handlers[APPROVED]["/generate"]
        if reply:
            t.handlers[APPROVED]["/generate"] = reply
        before = {o: t.count(o, "/generate") for o in (APPROVED, B)}
        r, after = in_flight(c, t, start, path, switch, img)
        t.handlers[APPROVED]["/generate"] = saved
        g = r["g1"]
        other = B if start == APPROVED else APPROVED
        rec = json.loads(records(tmp)[r["run_id"] + ".json"])
        sent_to_start = t.count(start, "/generate") - before[start]
        sent_to_other = t.count(other, "/generate") - before[other]
        ok = ((g["status"], g["mode"]) == want and g["origin"] == start and sent_to_start == 1 and sent_to_other == 0
              and rec["g1"]["origin"] == start and SV.G1.url == (switch if switch else None)
              and (rec["status"] == f"ok ({want[1]})" if want[0] == "ok" else not rec["status"].startswith("ok"))
              and (want[0] == "ok" or "description" not in g))
        rows.append(("binding", name, f"{g['status']} {g['mode']}", f"sent to {start.split('//')[1]} {sent_to_start}, to {other.split('//')[1]} {sent_to_other}; now {after['mode']}"))
        if not ok:
            bad.append(f"{name}: {g['status']} {g['mode']} origin {g.get('origin')} sent {sent_to_start}/{sent_to_other} now {SV.G1.url}")
    pairs = {(x["origin"] == APPROVED, x["token"]) for x in t.calls}
    rows.append(("tokens", "fake transport pairs (approved origin?, token)", sorted(pairs), ""))
    if pairs - {(True, "live"), (False, "dev")}:
        bad.append(f"token sent to the wrong kind of endpoint: {pairs}")


def standin_token_checks(bad, rows):
    from make_token import PATH, STANDIN_PATH, read_token
    live, dev = read_token(PATH), read_token(STANDIN_PATH)
    if not (live and dev) or live == dev or SI.TOKEN != dev:
        bad.append("stand-in does not hold its own development token")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), SI.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    codes = {}
    for label, tok in (("live token", live), ("dev token", dev)):
        codes[label] = GC.default_transport("GET", url + "/health", {"Authorization": f"Bearer {tok}"}, None, 5)[0]
    client = GC.G1Client()  # real token files; no approved origin
    client.set_url(url)
    import base64
    import hashlib
    raw = base64.b64decode(synthetic_image())
    r = client.describe(raw, "s.png", "fixture note", "req-1", hashlib.md5(raw).hexdigest())
    srv.shutdown()
    srv.server_close()
    rows.append(("tokens", "real stand-in", f"live token -> {codes['live token']}, dev token -> {codes['dev token']}", f"describe {r['status']} {r.get('kind')}"))
    if codes != {"live token": 401, "dev token": 200} or r["status"] != "ok" or r["kind"] != "standin":
        bad.append(f"stand-in token: {codes}, describe {r['status']}")


def main():
    bad, rows = [], []
    notebook_checks(bad, rows)
    standin_token_checks(bad, rows)
    binding_checks(bad, rows)
    for row in rows:
        print(" | ".join(str(x) for x in row))
    print("app1 binding test:", "FAIL " + "; ".join(bad) if bad else "ok")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
