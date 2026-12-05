"""Qwen worker, run by the .venv-qwen python; one JSON request per stdin line.

Request {"id", "path"} -> reply {"id", "vector_b64" (float32, 2048), "tokens"} or {"id", "error"}.
"""

import base64
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pipeline.encoders import qwen as Q  # noqa: E402


def reply(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main():
    from PIL import Image
    be = Q.QwenBackend()
    reply({"ready": True, "spec_id": Q.spec_id(), "revision": Q.SPEC["hf_revision"], "load_seconds": be.load_seconds,
           "device": be.device, "packages": be.packages})
    for line in sys.stdin:
        req = json.loads(line)
        try:
            with Image.open(req["path"]) as im:
                w, h = im.size
            v, got = be.embed([req["path"]], [Q.expected_tokens(w, h)])
            reply({"id": req["id"], "vector_b64": base64.b64encode(v[0].astype("float32").tobytes()).decode(), "tokens": got[0]})
        except BaseException as e:  # noqa: BLE001 (a refused check must not end the worker)
            reply({"id": req["id"], "error": f"{type(e).__name__}: {str(e)[:300]}"})


if __name__ == "__main__":
    main()
