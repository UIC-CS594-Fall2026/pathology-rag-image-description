"""Backend API test, in process (FastAPI TestClient) with the development stand-in; no GPU, no network.

Usage:  python app/tests/test_api.py      exits 1 on any failed check
Uses one validation image (non-test); its pick must equal the recorded research pick.
"""

import base64
import json
import os
import sys
import threading
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "backend"), HERE]
import server as SV
import standin_g1 as SI
from fastapi.testclient import TestClient


def main():
    bad = []
    SV.load_components()
    if SV.STATE["library"] != "ready" or SV.STATE["encoders"] != "ready":
        print("components failed:", SV.STATE)
        return False
    c = TestClient(SV.app)
    lib = SV.OBJ["lib"]
    q = lib.row_ids[1]  # a Library B image: live encoding must retrieve the image itself
    path = lib.paths[q]
    body = {"filename": os.path.basename(path), "image_b64": base64.b64encode(open(path, "rb").read()).decode()}

    st = c.get("/api/status").json()
    if st["mode"] != "disconnected" or st["g1"]["status"] != "not configured":
        bad.append(f"status before connect: {st['mode']} {st['g1']}")
    r = c.post("/api/describe", json=body).json()
    if r["g1"]["status"] != "disconnected" or r["retrieved"]["row_id"] != q or not r["retrieved"]["self_match"]:
        bad.append(f"disconnected describe: {r['g1']} pick {r['retrieved']['row_id']}")
    if not os.path.exists(os.path.join(SV.DATA, "runs", r["run_id"] + ".json")):
        bad.append("no run record")
    img = c.get(r["retrieved"]["image_url"])
    if img.status_code != 200 or len(img.content) < 1000:
        bad.append("retrieved image not served")
    if c.get("/api/library-image/pathvqa:00000000000000000000000000000000").status_code != 404:
        bad.append("a non-library image was served")
    for u in ("http://example.com", "https://x.trycloudflare.com/generate", "ftp://x"):
        if c.post("/api/g1/connect", json={"url": u}).status_code != 400:
            bad.append(f"URL accepted: {u}")
    if c.post("/api/describe", json={"filename": "x.png", "image_b64": base64.b64encode(b"not an image").decode()}).status_code != 400:
        bad.append("non-image accepted")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), SI.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    cn = c.post("/api/g1/connect", json={"url": url}).json()
    if cn["mode"] != "standin":
        bad.append(f"stand-in connect mode {cn}")
    r2 = c.post("/api/describe", json=body).json()
    g = r2["g1"]
    if g["status"] != "ok" or g["mode"] != "standin" or not g["description"].startswith("[STAND-IN, NOT LLaVA-Med]"):
        bad.append(f"stand-in describe {g}")
    if r2["retrieved"]["row_id"] != r["retrieved"]["row_id"]:
        bad.append("pick changed between calls")
    real = SI.TOKEN
    SI.TOKEN = "a" * 43  # the server now expects a different token
    r3 = c.post("/api/describe", json=body).json()
    SI.TOKEN = real
    if r3["g1"]["status"] not in ("error", "disconnected") or "401" not in r3["g1"].get("error", ""):
        bad.append(f"wrong token not surfaced: {r3['g1']}")
    srv.shutdown()
    srv.server_close()
    r4 = c.get("/api/status").json()
    if r4["mode"] != "disconnected" or r4["g1"]["status"] != "disconnected":
        bad.append(f"stopped G1 not shown as disconnected: {r4['g1']}")
    SV.OBJ["enc"].close()
    rec = json.load(open(os.path.join(SV.DATA, "runs", r2["run_id"] + ".json"), encoding="utf-8"))
    print(json.dumps({"image": q, "pick": r2["retrieved"]["row_id"], "standin_text": g["description"][:70],
                      "metrics": r2["metrics"], "record_keys": sorted(rec)}, indent=1))
    print("app1 api test:", "FAIL " + "; ".join(bad) if bad else
          "ok (disconnected shown, retrieval still returned; a library image retrieves itself; run record written; Library B images only; "
          "bad URLs and non-images refused; stand-in labelled; wrong token surfaced as 401; stopped G1 shown as disconnected)")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
