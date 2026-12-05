"""Live query encoders: PLIP and CONCH in this process, Qwen3-VL in a worker run by the .venv-qwen python.

Each encoder reads the same saved upload file, as the library vectors were made from image files. Models load offline.
"""

import base64
import itertools
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from pipeline import paths as P
from pipeline.encoders import conch, plip

WORKER = os.path.join(REPO, "pipeline", "encoders", "qwen_worker.py")


class QwenWorker:
    def __init__(self):
        if not os.path.exists(P.VENV_QWEN_PY):
            raise RuntimeError(f"Qwen venv python not found at {P.VENV_QWEN_PY}; run the setup script (or set S2_QWEN_PY)")
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"}
        self.p = subprocess.Popen([P.VENV_QWEN_PY, "-I", WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, encoding="utf-8", env=env, cwd=REPO)
        self.lock, self.ids = threading.Lock(), itertools.count()
        first = self._read()
        if not first.get("ready"):
            raise RuntimeError(f"Qwen worker did not start: {first}")
        self.info = first

    def _read(self):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"Qwen worker exited (code {self.p.poll()}); run python -I {WORKER} with the Qwen venv to see why")
            if line.startswith("{"):
                return json.loads(line)

    def encode(self, path):
        with self.lock:
            rid = next(self.ids)
            self.p.stdin.write(json.dumps({"id": rid, "path": os.path.abspath(path)}) + "\n")
            self.p.stdin.flush()
            r = self._read()
        if r.get("id") != rid or "error" in r:
            raise RuntimeError(f"Qwen embedding failed: {r.get('error', 'id mismatch')}")
        return np.frombuffer(base64.b64decode(r["vector_b64"]), dtype=np.float32).copy(), r["tokens"]

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            self.p.terminate()
            self.p.wait(timeout=20)


class Encoders:
    def __init__(self):
        t0 = time.time()
        self.plip = plip.load()
        self.conch = conch.load()
        self.qwen = QwenWorker()
        self.info = {"plip": {"device": self.plip[2]}, "conch": {**conch.SPEC, "device": self.conch[2]},
                     "qwen3vl": self.qwen.info, "load_seconds": round(time.time() - t0, 1)}

    def encode(self, path):
        """Unit vectors {plip, conch, qwen3vl} for one image file, plus seconds per encoder."""
        secs, out = {}, {}
        t = time.time()
        out["plip"] = plip.encode([path], *self.plip)[0].astype(np.float32)
        secs["plip"] = round(time.time() - t, 3)
        t = time.time()
        out["conch"] = conch.encode([path], *self.conch)[0].astype(np.float32)
        secs["conch"] = round(time.time() - t, 3)
        t = time.time()
        out["qwen3vl"], secs["qwen3vl_image_tokens"] = self.qwen.encode(path)
        secs["qwen3vl"] = round(time.time() - t, 3)
        for e, v in out.items():
            if v.ndim != 1 or not np.isfinite(v).all() or abs(float(np.linalg.norm(v)) - 1) > 1e-2:
                raise RuntimeError(f"{e}: live vector is not a finite unit vector")
        return out, secs

    def close(self):
        self.qwen.close()
