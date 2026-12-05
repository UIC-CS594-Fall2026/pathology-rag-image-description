"""Offline test of the live-connection guards: origin pinning, redirect refusal, preflight, reply verification.

Usage:  python app/tests/test_live_guard.py      exits 1 on any failed check
Synthetic fixtures only (generated image, fake library and encoders, temp record folder) and a fake G1 transport;
redirects are tested against two loopback servers. No model, no real data, no Colab, no tunnel, no network.
"""

import base64
import copy
import datetime
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "backend")]
import g1_client as GC
import server as SV
import standin_g1 as SI
from fastapi.testclient import TestClient
from PIL import Image

APPROVED = "https://approved-tunnel.trycloudflare.com"
TOKEN, DEV_TOKEN = "t" * 43, "d" * 43  # fixture live and stand-in tokens
NOTE = "synthetic note: fixture caption for the guard test"
BOGUS = "BOGUS-TEXT-THAT-MUST-NOT-BE-SAVED"


class FakeLib:
    paths = {"fixture:row1": None}

    def identity(self):
        return {"fixture": True}

    def guard_max(self, v):
        return 0.1

    def retrieve(self, v):
        return {"row_id": "fixture:row1", "source": "fixture", "image_id": "row1", "caption": NOTE, "caption_md5": "x", "note": NOTE,
                "fused_position": 1, "rank1_decided_by": "rrf", "ranks": {"plip": 1}, "similarity": {"plip": 0.5, "conch": 0.5, "qwen3vl": 0.5},
                "self_match": False, "top1_similarity": {"plip": 0.9, "conch": 0.9, "qwen3vl": 0.9},
                "low_match": False, "low_match_encoders": [], "lists": {}, "fused": [],
                "confidence": {"band": "low", "mean_similarity": 0.5, "test_hit": 0.122, "ci95": [0.0885, 0.1557]}}


class FakeEnc:
    info = {"fixture": True}

    def encode(self, path):
        return {"plip": np.ones(4), "conch": np.ones(4), "qwen3vl": np.ones(4)}, {}


class FakeTransport:
    """Records every request; health and generate replies are set per scenario. Asserts the origin of each request."""

    def __init__(self):
        self.calls, self.health, self.gen = [], None, None

    def __call__(self, method, url, headers, body, timeout):
        origin = url.rsplit("/", 1)[0]
        assert origin in (APPROVED,) or origin.startswith("http://127.0.0.1"), f"token sent to {origin}"
        tok = headers["Authorization"].split(" ", 1)[1]
        assert (tok == TOKEN) == (origin == APPROVED) and (tok == DEV_TOKEN) == origin.startswith("http://127.0.0.1"), "token kind mismatch"
        req = json.loads(body) if body else None
        self.calls.append({"path": url[len(origin):], "image": bool(req and req.get("image_b64")), "origin": origin})
        if url.endswith("/health"):
            if isinstance(self.health, Exception):
                raise self.health
            return self.health
        return self.gen(req)

    def generates(self):
        return sum(c["path"] == "/generate" for c in self.calls)


def frozen_health(**over):
    cfg = copy.deepcopy(GC.FROZEN_CONFIG)
    cfg["server"] = "fixture"
    h = {"status": "ready", "backend": "live", "config": cfg, "load": None, "requests": 0}
    for k, v in over.items():
        if k.startswith("cfg_"):
            key = k[4:]
            if v is None:
                cfg.pop(key)
            else:
                cfg[key] = v
        else:
            h[k] = v
    return 200, h


def good_reply(req, **over):
    out = {"request_id": req["request_id"], "backend": "live", "config": frozen_health()[1]["config"], "description": BOGUS,
           "tokens": 40, "stop": "eos", "seconds": 1.0, "prompt_md5": GC.expected_prompt_md5(req["caption"]),
           "image_md5": hashlib.md5(base64.b64decode(req["image_b64"])).hexdigest()}
    for k, v in over.items():
        if k == "cfg_revision":
            out["config"] = {**out["config"], "revision": v}
        elif k == "cfg_drop":
            out["config"] = {x: y for x, y in out["config"].items() if x != v}
        else:
            out[k] = v
    return 200, out


def synthetic_image():
    buf = io.BytesIO()
    Image.fromarray((np.random.default_rng(1).random((64, 64, 3)) * 255).astype("uint8")).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def records(data):
    d = os.path.join(data, "runs")
    return {f: open(os.path.join(d, f), encoding="utf-8").read() for f in os.listdir(d)} if os.path.isdir(d) else {}


def main():
    bad, rows = [], []
    fake = FakeTransport()
    tmp = tempfile.mkdtemp(prefix="app1_guard_")
    SV.DATA = tmp
    SV.OBJ.update(lib=FakeLib(), enc=FakeEnc())
    SV.STATE.update(library="ready", encoders="ready")
    SV.G1 = GC.G1Client(approved_origin=APPROVED, transport=fake, token_readers={"live": lambda: TOKEN, "standin": lambda: DEV_TOKEN})
    client = TestClient(SV.app)
    calls, pre_gen = {"n": 0}, {"n": 0}

    class Counting:
        def post(self, path, **kw):
            calls["n"] += path == "/api/describe"
            return client.post(path, **kw)

        def get(self, path, **kw):
            return client.get(path, **kw)

    c = Counting()
    img = synthetic_image()

    # A. origin pinning: refused before any request carries the token
    for url in ("https://other.trycloudflare.com", APPROVED + ":8443", APPROVED.replace("https", "http"), APPROVED + "/generate",
                "https://approved-tunnel.trycloudflare.com.evil.example", "https://user@approved-tunnel.trycloudflare.com",
                "http://192.168.1.5:8601", "https://example.com", "https://some-words.ngrok-free.app"):
        n = len(fake.calls)
        code = c.post("/api/g1/connect", json={"url": url}).status_code
        rows.append(("origin refused", url, code))
        if code != 400 or len(fake.calls) != n:
            bad.append(f"origin accepted or contacted: {url} ({code})")
    for bad_approval in ("https://example.com", "http://x.trycloudflare.com", "https://x.trycloudflare.com/path",
                         "http://x.ngrok-free.app", "https://x.ngrok-free.app.evil.example", "https://x.ngrok.io", "https://x.ngrok-free.app:8443"):
        try:
            GC.G1Client(approved_origin=bad_approval)
            bad.append(f"approval accepted: {bad_approval}")
        except ValueError:
            rows.append(("approval refused", bad_approval, "ValueError"))
    ng = GC.G1Client(approved_origin="https://Some-Words.ngrok-free.app/")  # ngrok free static origin: accepted and pinned
    try:
        ng.classify("https://other.ngrok-free.app")
        bad.append("ngrok approval accepted another ngrok origin")
    except ValueError:
        pass
    if ng.classify("https://some-words.ngrok-free.app")[1] != "live":
        bad.append("ngrok approval not pinned to its exact origin")
    rows.append(("approval accepted", "https://some-words.ngrok-free.app", "pinned; other ngrok origins refused"))
    if GC.G1Client().classify("http://127.0.0.1:8602")[1] != "standin":
        bad.append("loopback stand-in not preserved without an approval")
    try:
        GC.G1Client().classify(APPROVED)
        bad.append("tunnel origin accepted with no session approval")
    except ValueError:
        pass
    fake.health = frozen_health()
    if c.post("/api/g1/connect", json={"url": "https://APPROVED-TUNNEL.trycloudflare.com/"}).json()["mode"] != "live":
        bad.append("approved origin (case and trailing slash normalized) not accepted")

    # C. preflight failures: no image leaves
    preflight = {"status loading": frozen_health(status="loading"), "backend standin on tunnel": frozen_health(backend="standin"),
                 "seed missing": frozen_health(cfg_seed=None), "revision differs": frozen_health(cfg_revision="0" * 40),
                 "max_new_tokens 512": frozen_health(cfg_decoding={**GC.FROZEN_CONFIG["decoding"], "max_new_tokens": 512}),
                 "prompt P1": frozen_health(cfg_prompt="P1"), "runtime md5 differs": frozen_health(cfg_runtime_md5="f" * 32),
                 "health 401": (401, {"error": "unauthorized"}), "unreachable": urllib.error.URLError("fixture: no route")}
    for name, h in preflight.items():
        fake.health, fake.gen = h, lambda req: (_ for _ in ()).throw(AssertionError("generate called"))
        before = fake.generates()
        r = c.post("/api/describe", json={"filename": "s.png", "image_b64": img}).json()
        g = r["g1"]
        pre_gen["n"] += fake.generates() - before
        rec = json.loads(records(tmp)[r["run_id"] + ".json"])
        ok = (fake.generates() == before and g["image_sent"] is False and g["status"] in ("preflight_failed", "disconnected")
              and "description" not in g and r["retrieved"]["row_id"] == "fixture:row1" and not rec["status"].startswith("ok")
              and "description" not in rec["g1"])
        rows.append(("preflight", name, g["status"], g["reasons"][0][:70]))
        if not ok:
            bad.append(f"preflight {name}: {g}")

    # D. reply mismatches: no successful live record, text withheld
    fake.health = frozen_health()
    mismatch = {"request ID": {"request_id": "other-run"}, "image hash": {"image_md5": "0" * 32},
                "reply revision": {"cfg_revision": "1" * 40}, "reply config key missing": {"cfg_drop": "note_max_words"},
                "prompt hash": {"prompt_md5": "2" * 32}, "reply backend standin": {"backend": "standin"},
                "empty description": {"description": "  "}, "no config": {"config": None}}
    for name, over in mismatch.items():
        fake.gen = lambda req, over=over: good_reply(req, **over)
        before = fake.generates()
        r = c.post("/api/describe", json={"filename": "s.png", "image_b64": img}).json()
        g = r["g1"]
        text = records(tmp)[r["run_id"] + ".json"]
        rec = json.loads(text)
        ok = (fake.generates() == before + 1 and g["status"] == "rejected" and "description" not in g and BOGUS not in json.dumps(r)
              and BOGUS not in text and not rec["status"].startswith("ok") and r["retrieved"]["caption"] == NOTE and g["reasons"])
        rows.append(("reply", name, g["status"], g["reasons"][0][:70]))
        if not ok:
            bad.append(f"mismatch {name}: {g}")

    # E. a fully matching synthetic reply is accepted (fixture, not a live result)
    fake.gen = lambda req: good_reply(req)
    r = c.post("/api/describe", json={"filename": "s.png", "image_b64": img}).json()
    if r["g1"]["status"] != "ok" or r["g1"]["mode"] != "live" or not r["g1"].get("verified") or r["status"] != "ok (live)":
        bad.append(f"matching fixture reply not accepted: {r['g1']}")
    rows.append(("reply", "all fields match (fixture)", r["g1"]["status"], r["status"]))

    # B. redirects refused with the real transport (two loopback servers)
    hits = {"target": 0}

    class Target(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            hits["target"] += 1
            self.send_response(200)
            self.end_headers()

        do_POST = do_GET

    target = ThreadingHTTPServer(("127.0.0.1", 0), Target)

    class Redirector(SI.H):
        def do_POST(self):
            self.send_response(307)
            self.send_header("Location", f"http://127.0.0.1:{target.server_address[1]}/generate")
            self.end_headers()

    class RedirectAll(Redirector):
        do_GET = Redirector.do_POST

    servers = [target, ThreadingHTTPServer(("127.0.0.1", 0), Redirector), ThreadingHTTPServer(("127.0.0.1", 0), RedirectAll)]
    for s in servers:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    tok = SI.TOKEN
    SV.G1 = GC.G1Client()  # real transport, real token file, loopback only
    for label, srv in (("health redirect", servers[2]), ("generate redirect", servers[1])):
        SV.G1.set_url(f"http://127.0.0.1:{srv.server_address[1]}")
        r = c.post("/api/describe", json={"filename": "s.png", "image_b64": img}).json()
        g = r["g1"]
        rows.append(("redirect", label, g["status"], g["reasons"][0][:70]))
        if hits["target"] != 0 or g["status"] == "ok" or "redirect refused" not in " ".join(g["reasons"]):
            bad.append(f"{label}: target hits {hits['target']}, {g}")

    # F. the loopback stand-in still works end to end with the real transport
    SV.G1.set_url(f"http://127.0.0.1:{servers[1].server_address[1]}")
    stand = ThreadingHTTPServer(("127.0.0.1", 0), SI.H)
    threading.Thread(target=stand.serve_forever, daemon=True).start()
    SV.G1.set_url(f"http://127.0.0.1:{stand.server_address[1]}")
    r = c.post("/api/describe", json={"filename": "s.png", "image_b64": img}).json()
    if r["g1"]["status"] != "ok" or r["g1"]["mode"] != "standin" or not r["g1"]["description"].startswith("[STAND-IN, NOT LLaVA-Med]"):
        bad.append(f"stand-in broken: {r['g1']}")
    rows.append(("stand-in", "loopback, real transport", r["g1"]["status"], r["g1"].get("mode")))
    for s in servers + [stand]:
        s.shutdown()
        s.server_close()
    if SI.TOKEN != tok:
        bad.append("token changed")

    recs = [json.loads(t) for t in records(tmp).values()]
    summary = {"run_id": f"app1-live-guard-test-{datetime.datetime.now():%Y%m%dT%H%M%S}", "records": len(recs),
               "successful_records": sorted(x["status"] for x in recs if x["status"].startswith("ok")),
               "records_containing_bogus_text": sum(BOGUS in json.dumps(x) for x in recs if not x["status"].startswith("ok")),
               "describe_calls": calls["n"], "fake_transport_requests": len(fake.calls),
               "requests_to_unapproved_origins": sum(x["origin"] != APPROVED and not x["origin"].startswith("http://127.0.0.1") for x in fake.calls),
               "generate_calls_during_failed_preflight": pre_gen["n"]}
    if len(recs) != calls["n"] or summary["successful_records"] != ["ok (live)", "ok (standin)"] or summary["records_containing_bogus_text"]:
        bad.append(f"records: {summary}")
    shutil.rmtree(tmp, ignore_errors=True)
    for row in rows:
        print(" | ".join(str(x) for x in row))
    print(json.dumps(summary, indent=1))
    print("app1 live guard test:", "FAIL " + "; ".join(bad) if bad else "ok")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
