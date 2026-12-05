"""Local backend: upload -> FUSION3-v1 over Library B (k1, reranking off) -> G1 on a GPU notebook -> description + source.

Usage:  python app/backend/server.py [--port 8600] [--approve-g1-origin https://<name>.trycloudflare.com or https://<name>.ngrok-free.app] [--g1-url URL]
Serves the built React page at http://127.0.0.1:8600 and the API under /api. Binds to 127.0.0.1 only.
Each /api/describe call gets a run ID; its record (config, outputs, metrics) goes to data/app/runs/.
"""

import argparse
import base64
import datetime
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
import traceback
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import retrieval as RB
from pipeline import paths as P
from g1_client import G1Client

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

DATA = P.APP
DIST = os.path.join(HERE, "..", "frontend", "dist")
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 40_000_000
FORMATS = {"JPEG": ".jpg", "PNG": ".png", "TIFF": ".tif", "BMP": ".bmp", "WEBP": ".webp"}
APP_VERSION = "app1-backend-v1"
CONFIG_STATEMENT = ("LLaVA-Med v1.5 Mistral 7B @ 91bb16c1 with the short conservative description prompt (md5 3bf99f50) and one "
                    "caption from the PathVQA train + ARCH library, picked by reciprocal rank fusion over PLIP, CONCH and "
                    "Qwen3-VL-Embedding-2B, reranking off. The PathVQA-only library scored slightly higher on validation; this "
                    "library was chosen for the demo. Judge hit is not human-validated. Research demo, not a diagnosis.")

STATE = {"library": "loading", "encoders": "loading", "search": "loading", "error": None, "started": time.time()}
OBJ = {"lib": None, "enc": None, "cap": None}
G1 = G1Client()
RUN_LOCK = threading.Lock()
LOG_LOCK = threading.Lock()
app = FastAPI(title="App 1", docs_url=None, redoc_url=None)


def load_components():
    try:  # caption search first: it needs no model and works without the GPU server
        import caption_search as CS
        OBJ["cap"] = CS.CaptionIndex()
        STATE["search"] = "ready" if OBJ["cap"].thumbs else "ready (no thumbnails; run scripts/build_library.py)"
    except BaseException as e:
        STATE["search"], STATE["search_error"] = "failed", f"{type(e).__name__}: {e}"
        traceback.print_exc()
    try:
        t = time.time()
        OBJ["lib"] = RB.LibraryB()
        STATE["library"], STATE["library_seconds"] = "ready", round(time.time() - t, 1)
        import encoders_live as EL
        t = time.time()
        OBJ["enc"] = EL.Encoders()
        STATE["encoders"], STATE["encoders_seconds"] = "ready", round(time.time() - t, 1)
    except BaseException as e:  # a failed pin check is reported, not fatal
        STATE["error"] = f"{type(e).__name__}: {e}"
        for k in ("library", "encoders"):
            if STATE[k] == "loading":
                STATE[k] = "failed"
        traceback.print_exc()


def mode_of(g):
    """Connection mode shown on the page; 'live' needs the approved origin, backend 'live' and no config problem."""
    if g.get("status") != "ready":
        return "disconnected"
    if g.get("kind") == "live":
        return "live" if g.get("backend") == "live" and not g.get("config_problems") else "unverified"
    return "standin"


@app.get("/api/status")
def status():
    g = G1.health()
    return {"app": APP_VERSION, "library": STATE["library"], "encoders": STATE["encoders"], "search": STATE["search"],
            "search_error": STATE.get("search_error"), "error": STATE["error"],
            "g1": g, "mode": mode_of(g), "config_statement": CONFIG_STATEMENT,
            "library_rows": len(OBJ["lib"].row_ids) if OBJ["lib"] else None}


@app.post("/api/g1/connect")
def connect(body: dict = Body(...)):
    url = (body.get("url") or "").strip()
    try:
        g = G1.set_url(url or None)  # only the session's approved tunnel origin or a loopback stand-in
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"g1": g, "mode": mode_of(g)}


@app.get("/api/library-image/{row_id:path}")
def library_image(row_id: str):
    cap = OBJ["cap"]
    if not cap or row_id not in cap.by_id:  # Library B rows only (PathVQA train and ARCH); nothing else is served
        raise HTTPException(404, "not a library image")
    return FileResponse(cap.by_id[row_id]["path"])


@app.get("/api/library-thumb/{row_id:path}")
def library_thumb(row_id: str):
    cap = OBJ["cap"]
    if not cap or row_id not in cap.by_id:
        raise HTTPException(404, "not a library image")
    return FileResponse(cap.thumb_path(row_id) or cap.by_id[row_id]["path"])


@app.get("/api/search")
def search(q: str = "", offset: int = 0, limit: int = 20):
    """Caption search over Library B; no model, no G1 call. Each search gets an ID and a log line."""
    cap = OBJ["cap"]
    if not cap:
        raise HTTPException(503, f"caption search not ready ({STATE['search']})")
    if offset < 0 or not 1 <= limit <= 100:
        raise HTTPException(400, "offset must be >= 0 and limit 1 to 100")
    t = time.perf_counter()
    try:
        r = cap.search(q, offset, limit)
    except ValueError as e:
        raise HTTPException(400, str(e))
    r["search_id"] = f"app1-search-{datetime.datetime.now():%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    r["total_ms"] = round(1000 * (time.perf_counter() - t), 1)
    with LOG_LOCK:
        os.makedirs(DATA, exist_ok=True)
        with open(os.path.join(DATA, "search_log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"search_id": r["search_id"], "created": datetime.datetime.now().isoformat(timespec="seconds"),
                                "term": r["term"], "offset": offset, "limit": limit, "total": r["total"], "by_source": r["by_source"],
                                "returned": len(r["results"]), "search_ms": r["search_ms"], "rule": r["rule"]["version"],
                                "rows_md5": RB.L.ROWS_MD5}) + "\n")
    return r


def decode_upload(body):
    from PIL import Image
    try:
        raw = base64.b64decode(body.get("image_b64", ""), validate=True)
    except Exception:
        raise HTTPException(400, "image is not valid base64")
    if not raw or len(raw) > MAX_BYTES:
        raise HTTPException(413, "image missing or larger than 20 MB")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            fmt, (w, h) = im.format, im.size
            im.verify()
    except Exception:
        raise HTTPException(400, "file is not a readable image")
    if fmt not in FORMATS or w * h > MAX_PIXELS or min(w, h) < 16:
        raise HTTPException(400, f"unsupported image ({fmt}, {w}x{h}); use JPEG, PNG, TIFF, BMP or WEBP")
    return raw, fmt, w, h


def write_record(rec):
    os.makedirs(os.path.join(DATA, "runs"), exist_ok=True)
    with open(os.path.join(DATA, "runs", f"{rec['run_id']}.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)


@app.post("/api/describe")
def describe(body: dict = Body(...)):
    lib, enc = OBJ["lib"], OBJ["enc"]
    if not (lib and enc):
        raise HTTPException(503, f"retrieval not ready (library {STATE['library']}, encoders {STATE['encoders']})")
    raw, fmt, w, h = decode_upload(body)
    md5 = hashlib.md5(raw).hexdigest()
    run_id = f"app1-describe-{datetime.datetime.now():%Y%m%dT%H%M%S}-{md5[:8]}-{uuid.uuid4().hex[:6]}"  # unique per call
    name = os.path.basename(str(body.get("filename") or "upload"))[:120]
    folder = os.path.join(DATA, "uploads", run_id)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "upload" + FORMATS[fmt])
    with open(path, "wb") as f:
        f.write(raw)
    rec = {"run_id": run_id, "created": datetime.datetime.now().isoformat(timespec="seconds"), "app": APP_VERSION,
           "config": {"statement": CONFIG_STATEMENT, "retrieval": lib.identity(), "encoders": enc.info},
           "input": {"filename": name, "md5": md5, "format": fmt, "width": w, "height": h, "bytes": len(raw)}, "metrics": {}}
    t0 = time.time()
    with RUN_LOCK:  # one GPU request at a time
        vecs, secs = enc.encode(path)
        rec["metrics"]["encode_seconds"] = secs
        guard = lib.guard_max(vecs["conch"])
        rec["metrics"]["test_guard_max_cos"] = round(guard, 4)
        if guard >= RB.GUARD_COS:
            os.remove(path)
            rec["status"] = "refused: matches a held-out test image"
            write_record(rec)
            return JSONResponse(status_code=422, content={"run_id": run_id, "error": "This image matches one of the 858 held-out "
                                                          "test images and is refused (test inputs stay untouched). Use a non-test image."})
        t = time.time()
        r = lib.retrieve(vecs)
        rec["metrics"]["retrieve_ms"] = round(1000 * (time.time() - t), 1)
        if r["low_match"]:  # not like any library image: refuse before G1, nothing is sent
            rec["metrics"]["top1_similarity"] = r["top1_similarity"]
            rec["status"] = "refused: low match (probably not a pathology image)"
            write_record(rec)
            return JSONResponse(status_code=422, content={"run_id": run_id, "error": "This does not look like a pathology specimen "
                                                          "image. Please upload a microscope or gross pathology image."})
    retrieved = {k: r[k] for k in ("row_id", "source", "image_id", "caption", "caption_md5", "note", "fused_position",
                                   "rank1_decided_by", "ranks", "similarity", "self_match", "top1_similarity",
                                   "low_match", "low_match_encoders", "confidence")}
    retrieved["image_url"] = f"/api/library-image/{r['row_id']}"
    rec["retrieval"] = {**retrieved, "lists": r["lists"], "fused": r["fused"]}
    t = time.time()
    g = G1.describe(raw, name, r["note"], run_id, md5)  # preflight, then the original upload bytes and the 60-word note, then verify
    rec["metrics"]["g1_round_trip_seconds"] = round(time.time() - t, 2)
    g["mode"] = g["kind"] if g["status"] == "ok" else "none"  # live or standin only after verification
    if g["status"] != "ok":
        g["error"] = "; ".join(g.get("reasons") or [g["status"]])
    rec["g1"] = g
    rec["metrics"]["total_seconds"] = round(time.time() - t0, 2)
    rec["status"] = f"ok ({g['mode']})" if g["status"] == "ok" else f"retrieval only (LLaVA-Med {g['status']})"
    write_record(rec)
    return {"run_id": run_id, "status": rec["status"], "input": rec["input"], "retrieved": retrieved, "g1": g,
            "metrics": rec["metrics"], "config_statement": CONFIG_STATEMENT}


RUN_ID_OK = re.compile(r"^app1-describe-\d{8}T\d{6}-[0-9a-f]{8}-[0-9a-f]{6}$")


@app.get("/api/upload-image/{run_id}")
def upload_image(run_id: str):
    """The saved upload of one Describe run, so the page can show it again after a refresh."""
    if not RUN_ID_OK.match(run_id):
        raise HTTPException(404, "unknown run")
    folder = os.path.join(DATA, "uploads", run_id)
    files = sorted(f for f in os.listdir(folder) if f.startswith("upload.")) if os.path.isdir(folder) else []
    if not files:
        raise HTTPException(404, "upload not kept for this run")
    return FileResponse(os.path.join(folder, files[0]))


if os.path.isdir(DIST):
    app.mount("/", StaticFiles(directory=DIST, html=True), name="page")


def main():
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8600)
    ap.add_argument("--approve-g1-origin", help="the one https trycloudflare.com or ngrok-free.app/.dev origin approved for this session")
    ap.add_argument("--g1-url")
    a = ap.parse_args()
    global G1
    G1 = G1Client(approved_origin=a.approve_g1_origin)
    if a.g1_url:
        G1.set_url(a.g1_url)
    threading.Thread(target=load_components, daemon=True).start()
    print(f"App backend on http://127.0.0.1:{a.port} (page {'served' if os.path.isdir(DIST) else 'not built yet'}; data {P.DATA})", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
