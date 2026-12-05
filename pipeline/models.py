"""Pinned model snapshots, downloaded by scripts/download_models.py into plain folders under data/models/."""

import os

from pipeline import paths as P

MODELS = {
    "plip": {"repo": "vinid/plip", "revision": "67ade53ddd32195868f422585f72698ef5d15094", "weights": "pytorch_model.bin",
             "sha256": "98a7f8d2a1f4a8fc8f6dedb3a16ff7efbe02a7ef67c93904c80bca9767c69630", "bytes": 605241933,
             "gated": False, "env": "main", "licence": "see the model card (research use; derived from Twitter data)"},
    "conch": {"repo": "MahmoodLab/CONCH", "revision": "f9ca9f877171a28ade80228fb195ac5d79003357", "weights": "pytorch_model.bin",
              "sha256": "40a9644b9ba0e83a74576e0a5e5f7313599fa9c9cdaf3c20f8a3e271b0e9ae7c", "bytes": 802235437,
              "gated": True, "env": "main", "licence": "CC BY-NC-ND 4.0, gated: request access on Hugging Face and use your own token"},
    "qwen3vl": {"repo": "Qwen/Qwen3-VL-Embedding-2B", "revision": "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
                "weights": "model.safetensors",
                "sha256": "c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1", "bytes": 4255140312,
                "gated": False, "env": "qwen", "licence": "Apache-2.0"},
}


def model_dir(name):
    return os.path.join(P.MODELS, name)


def weights_ok(name, full=True):
    """Weights present with the pinned size, and the pinned sha256 when full."""
    m = MODELS[name]
    w = os.path.join(model_dir(name), m["weights"])
    if not os.path.exists(w) or os.path.getsize(w) != m["bytes"]:
        return False
    return not full or P.sha256_file(w) == m["sha256"]


def require(name, full=False):
    if not weights_ok(name, full):
        raise SystemExit(f"{name} weights missing or not the pinned file in {model_dir(name)}; "
                         f"run python scripts/download_models.py --only {name}")
    return model_dir(name)
