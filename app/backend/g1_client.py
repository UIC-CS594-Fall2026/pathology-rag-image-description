"""Client for the G1 server (GPU notebook via the approved tunnel origin, or the loopback development stand-in).

The bearer token (secrets file only) is sent to two kinds of origin: the one https tunnel origin the operator approved at
backend start (--approve-g1-origin), or a loopback stand-in. No proxies, no redirects. An image is sent only after a
preflight finds a ready server with the complete frozen G1 configuration; a reply is accepted only if its config,
request ID, image hash and prompt hash match. Each Describe is bound to one endpoint snapshot (origin, kind, token)
from preflight through reply verification; a reconnect meanwhile affects only later requests. Live and stand-in use
separate tokens: the live token only for the approved origin, the development token only for loopback.
"""

import base64
import hashlib
import ipaddress
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import NamedTuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "pipeline", "generation")]
from make_token import PATH, STANDIN_PATH, read_token
import active_prompt as AP  # frozen C1; only used to recompute the expected prompt hash

FROZEN_CONFIG = {"generator": "G1", "repo": "microsoft/llava-med-v1.5-mistral-7b", "revision": "91bb16c122001ddc9cf1fd36ce1dae09448943a2",
                 "prompt": "C1", "prompt_md5": "3bf99f50a7e7123d6c0fd9a2629632ce",
                 "decoding": {"do_sample": False, "num_beams": 1, "max_new_tokens": 256, "use_cache": True},
                 "seed": 0, "k": 1, "note_max_words": 60, "runtime_md5": "8c6f5923703055d785ffecf0025401e8"}
TUNNEL_HOST = re.compile(r"^[a-z0-9-]+\.(trycloudflare\.com|ngrok-free\.app|ngrok-free\.dev)$")  # Cloudflare quick or ngrok free static


class RedirectRefused(Exception):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RedirectRefused(f"HTTP {code} redirect refused (the token is never forwarded)")


def default_transport(method, url, headers, body, timeout):
    """One request, no proxies and no redirects; returns (status, parsed JSON)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect)
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with opener.open(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read()[:300].decode(errors="replace")}


def loopback(host):
    try:
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def origin_of(url):
    """Normalized scheme://host[:port]; refuses paths, queries, fragments and credentials."""
    u = urllib.parse.urlparse(str(url).strip())
    if u.scheme not in ("http", "https") or not u.hostname or u.path not in ("", "/") or u.query or u.fragment or u.username or u.password:
        raise ValueError("give the base URL only, e.g. https://name.trycloudflare.com")
    port = f":{u.port}" if u.port and u.port != {"http": 80, "https": 443}[u.scheme] else ""
    return f"{u.scheme}://{u.hostname.lower()}{port}"


def approved_tunnel_origin(url):
    """The operator's session approval: one https trycloudflare.com or ngrok free origin on the default port, nothing else."""
    o = origin_of(url)
    u = urllib.parse.urlparse(o)
    if u.scheme != "https" or u.port or not TUNNEL_HOST.match(u.hostname):
        raise ValueError("the approved origin must be https://<name>.trycloudflare.com or https://<name>.ngrok-free.app")
    return o


def config_problems(cfg):
    """Every frozen G1 config key must be present and exactly equal (extra keys such as 'server' are ignored)."""
    if not isinstance(cfg, dict):
        return ["no configuration in the reply"]
    return [f"config {k}: got {cfg.get(k, 'missing')!r}, frozen {v!r}" for k, v in FROZEN_CONFIG.items() if cfg.get(k, "missing") != v]


def expected_prompt_md5(note):
    return hashlib.md5(AP.generator_prompt([note]).encode()).hexdigest()


class Endpoint(NamedTuple):
    origin: str
    kind: str  # "live" (approved tunnel) or "standin" (loopback)


class G1Client:
    def __init__(self, approved_origin=None, transport=default_transport, token_readers=None):
        self.approved = approved_tunnel_origin(approved_origin) if approved_origin else None
        self.transport = transport
        self.tokens = token_readers or {"live": lambda: read_token(PATH), "standin": lambda: read_token(STANDIN_PATH)}
        self.ep, self.last = None, {"status": "not configured"}

    @property
    def url(self):
        return self.ep.origin if self.ep else None

    @property
    def kind(self):
        return self.ep.kind if self.ep else None

    def classify(self, url):
        """'standin' for a loopback origin, 'live' for the approved tunnel origin; anything else raises."""
        o = origin_of(url)
        if loopback(urllib.parse.urlparse(o).hostname):
            return o, "standin"
        if self.approved and o == self.approved:
            return o, "live"
        raise ValueError(f"{o} is not the approved tunnel origin for this session "
                         f"({self.approved or 'none approved'}); restart the backend with --approve-g1-origin to change it")

    def set_url(self, url):
        self.ep = Endpoint(*self.classify(url)) if url else None
        return self.health()

    def _req(self, ep, path, body=None, timeout=10):
        """One request to the bound endpoint, with the token of its kind only."""
        if tuple(self.classify(ep.origin)) != tuple(ep):  # re-checked before every request that carries a token
            raise RuntimeError("endpoint no longer allowed")
        token = self.tokens[ep.kind]()
        if not token:
            raise RuntimeError(f"{ep.kind} token file missing: run python app/make_token.py"
                               + (" --standin" if ep.kind == "standin" else ""))
        data = json.dumps(body).encode() if body is not None else None
        code, out = self.transport("POST" if body is not None else "GET", ep.origin + path,
                                   {"Authorization": f"Bearer {token}", "Content-Type": "application/json", "User-Agent": "app1-backend",
                                    "ngrok-skip-browser-warning": "1"},
                                   data, timeout)
        if code != 200:
            raise RuntimeError(f"HTTP {code} from the LLaVA-Med server: {str(out.get('error', ''))[:200]}")
        return out

    def health(self, ep=None):
        """Never raises; status 'not configured', 'disconnected', or the server's own status. Default: current endpoint."""
        ep = ep or self.ep
        if not ep:
            out = {"status": "not configured", "backend": None, "approved_origin": self.approved}
        else:
            t = time.time()
            try:
                h = self._req(ep, "/health")
                cfg = h.get("config")
                out = {"status": h.get("status"), "backend": h.get("backend"), "kind": ep.kind, "config": cfg,
                       "config_problems": config_problems(cfg) if ep.kind == "live" else None,
                       "gpu": (h.get("load") or {}).get("env", {}).get("gpu") if isinstance(h.get("load"), dict) else None,
                       "requests": h.get("requests"), "latency_ms": round(1000 * (time.time() - t))}
            except Exception as e:
                out = {"status": "disconnected", "backend": None, "kind": ep.kind, "error": f"{type(e).__name__}: {str(e)[:200]}"}
            out.update(origin=ep.origin, approved_origin=self.approved)
        if ep == self.ep:
            self.last = out
        return out

    def preflight(self, ep):
        """(ok, reasons, health) for one endpoint. Live: ready, backend 'live', complete frozen config. Stand-in: ready, 'standin'."""
        h = self.health(ep)
        if h["status"] in ("not configured", "disconnected"):
            return False, [h.get("error") or "the LLaVA-Med GPU server is not connected"], h
        why = [] if h["status"] == "ready" else [f"server status is {h['status']!r}, not 'ready'"]
        if ep.kind == "live":
            if h.get("backend") != "live":
                why.append(f"server reports backend {h.get('backend')!r}, not 'live'")
            why += config_problems(h.get("config"))
        elif h.get("backend") != "standin":
            why.append(f"a loopback server must be the stand-in, not {h.get('backend')!r}")
        return not why, why, h

    def describe(self, image_bytes, filename, note, request_id, image_md5):
        """Preflight, send and verify on the endpoint current at the start. Status: ok | disconnected | preflight_failed |
        rejected | error. The text is returned only when ok."""
        ep = self.ep  # the binding: nothing below reads self.ep again
        if not ep:
            return {"kind": None, "origin": None, "status": "disconnected", "reasons": ["the LLaVA-Med GPU server is not connected"], "image_sent": False}
        base = {"kind": ep.kind, "origin": ep.origin, "bound_endpoint": f"{ep.kind} {ep.origin}"}
        ok, why, h = self.preflight(ep)
        if not ok:
            return {**base, "status": "disconnected" if h["status"] in ("not configured", "disconnected") else "preflight_failed",
                    "reasons": why, "image_sent": False}
        body = {"request_id": request_id, "filename": filename, "caption": note, "image_b64": base64.b64encode(image_bytes).decode()}
        try:
            out = self._req(ep, "/generate", body, timeout=300)
        except Exception as e:
            return {**base, "status": "error", "reasons": [f"{type(e).__name__}: {str(e)[:300]}"], "image_sent": True}
        text = out.get("description")
        why = []
        if out.get("request_id") != request_id:
            why.append(f"request ID {out.get('request_id')!r} differs from {request_id!r}")
        if out.get("image_md5") != image_md5:
            why.append(f"image hash {out.get('image_md5')!r} differs from the upload {image_md5!r}")
        if not isinstance(text, str) or not text.strip():
            why.append("empty description")
        if ep.kind == "live":
            if out.get("backend") != "live":
                why.append(f"reply backend {out.get('backend')!r}, not 'live'")
            why += config_problems(out.get("config"))
            if out.get("prompt_md5") != expected_prompt_md5(note):
                why.append("prompt hash differs from the frozen description prompt with this note")
        elif out.get("backend") != "standin":
            why.append("loopback reply is not marked as the stand-in")
        meta = {k: out.get(k) for k in ("tokens", "stop", "seconds", "prompt_md5", "config", "backend")}
        if why:
            return {**base, "status": "rejected", "reasons": why, "image_sent": True, "backend": out.get("backend"),
                    "description_md5": hashlib.md5(str(text).encode()).hexdigest()}
        return {**base, **meta, "status": "ok", "description": text, "image_sent": True, "verified": True}
