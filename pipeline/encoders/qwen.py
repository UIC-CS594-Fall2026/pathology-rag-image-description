"""Qwen3-VL-Embedding-2B image encoder, image-to-image only. Runs in its own venv (.venv-qwen, newer transformers).

SPEC is the frozen research spec unchanged (spec_id 8c9601e736); weights sha256 and the model's embedder script md5 are
checked before load, and every image must yield exactly the expected image-token count.
"""

import hashlib
import importlib.util
import json
import math
import os
import time

import numpy as np

from pipeline.models import MODELS, require

SPEC = {
    "version": "qwen3vl-emb-spec-v1",
    "hf_repo": "Qwen/Qwen3-VL-Embedding-2B",
    "hf_revision": "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
    "weights_file": "model.safetensors",
    "weights_sha256": "c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1",
    "weights_bytes": 4255140312,
    "embedder_file": "scripts/qwen3_vl_embedding.py",
    "embedder_md5": "315f9f094ebc95e04a30846825bde622",
    "github_reference": "QwenLM/Qwen3-VL-Embedding @ 393e2978d27852b0d0230d6994f37f9c15bed73c (same single-image path)",
    "license": "apache-2.0, not gated (no token)",
    "packages": {"torch": "2.8.0", "torchvision": "0.23.0", "transformers": "4.57.3", "qwen-vl-utils": "0.0.14",
                 "huggingface_hub": "0.36.2"},
    "input": "one image only, given as a local file path; no text, caption, question, answer or System 1 text",
    "instruction": "Represent the user's input.",
    "instruction_note": "model-card default system instruction, identical for library and query images; not tuned",
    "image_patch_size": 16, "resize_factor": 32, "min_pixels": 4096, "max_pixels": 1843200,
    "resize": "qwen_vl_utils 0.0.14 fetch_image: to_rgb, smart_resize(factor 32, min/max pixels above), PIL resize; "
              "processor called with do_resize=False (as the pinned embedder does)",
    "max_length": 8192,
    "dtype": "bfloat16", "attn_implementation": "sdpa",
    "pooling": "last token of the attention mask (embedder _pooling_last)",
    "normalization": "pooled vector cast to float32, then L2-normalized in float32",
    "dim": 2048, "mrl_truncation": "none (full 2048)",
    "null_fallback_guard": "every row must hold exactly the manifest's expected image-token count (id 151655); the "
                           "embedder's silent NULL-text fallback on a vision error is therefore refused",
    "batch_rule": "bench measures batch 1, 4, 8 on train images; embed uses the smallest batch whose projected full run "
                  "is <= 45 min and whose min cosine to batch 1 is >= 0.999; if none, the fastest valid batch",
}
IMAGE_TOKEN_ID = 151655
assert SPEC["weights_sha256"] == MODELS["qwen3vl"]["sha256"] and SPEC["hf_revision"] == MODELS["qwen3vl"]["revision"]


def spec_id():
    return hashlib.md5(json.dumps(SPEC, sort_keys=True).encode("utf-8")).hexdigest()[:10]


def smart_resize(h, w, factor=32, min_pixels=4096, max_pixels=1843200):
    """qwen_vl_utils 0.0.14 smart_resize, copied so the expected token count is known before the model runs."""
    if max(h, w) / min(h, w) > 200:
        raise ValueError("aspect ratio above 200")
    hb, wb = max(factor, round(h / factor) * factor), max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        b = math.sqrt(h * w / max_pixels)
        hb, wb = math.floor(h / b / factor) * factor, math.floor(w / b / factor) * factor
    elif hb * wb < min_pixels:
        b = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * b / factor) * factor, math.ceil(w * b / factor) * factor
    return hb, wb


def expected_tokens(w, h):
    hb, wb = smart_resize(h, w, SPEC["resize_factor"], SPEC["min_pixels"], SPEC["max_pixels"])
    return hb * wb // (SPEC["resize_factor"] ** 2)


def check_packages():
    from importlib.metadata import version
    bad = {p: (version(p), v) for p, v in SPEC["packages"].items() if version(p).split("+")[0] != v}
    if bad:
        raise SystemExit(f"Qwen venv packages differ from the pins: {bad}")
    return {p: version(p) for p in SPEC["packages"]}


class QwenBackend:
    """The pinned embedder script from the pinned snapshot folder; weights sha256-checked before load."""

    def __init__(self):
        import torch
        snap = require("qwen3vl", full=True)
        ef = os.path.join(snap, SPEC["embedder_file"])
        if hashlib.md5(open(ef, "rb").read()).hexdigest() != SPEC["embedder_md5"]:
            raise SystemExit("embedder script differs from the pinned md5")
        spec = importlib.util.spec_from_file_location("qwen3_vl_embedding_pinned", ef)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.packages = check_packages()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        t0 = time.time()
        self.emb = mod.Qwen3VLEmbedder(model_name_or_path=snap, max_length=SPEC["max_length"], min_pixels=SPEC["min_pixels"],
                                       max_pixels=SPEC["max_pixels"], default_instruction=SPEC["instruction"],
                                       torch_dtype=getattr(torch, SPEC["dtype"]), attn_implementation=SPEC["attn_implementation"])
        self.load_seconds = round(time.time() - t0, 1)

    def embed(self, paths, tokens):
        import torch.nn.functional as F
        conv = [self.emb.format_model_input(image=os.path.abspath(p), instruction=SPEC["instruction"]) for p in paths]
        inputs = self.emb._preprocess_inputs(conv)
        got = (inputs["input_ids"] == IMAGE_TOKEN_ID).sum(1).tolist()
        if got != list(tokens):  # also catches the embedder's NULL-text fallback
            raise SystemExit(f"image-token counts {got} differ from the expected {list(tokens)}")
        if inputs["input_ids"].shape[1] >= SPEC["max_length"]:
            raise SystemExit("an input reached max_length; truncation is not allowed")
        inputs = {k: v.to(self.emb.model.device) for k, v in inputs.items()}
        out = self.emb.forward(inputs)
        pooled = self.emb._pooling_last(out["last_hidden_state"], out["attention_mask"])
        return F.normalize(pooled.float(), p=2, dim=-1).cpu().numpy().astype(np.float32), got
