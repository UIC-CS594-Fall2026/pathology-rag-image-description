"""PLIP image encoder (vinid/plip), the loader the project used for every PLIP vector; L2-normalised 512-d output."""

import numpy as np

from pipeline.models import require

BATCH = 64


def load():
    import torch
    from transformers import CLIPModel, CLIPProcessor
    d = require("plip")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = CLIPModel.from_pretrained(d, dtype=dtype).to(device).eval()
    return model, CLIPProcessor.from_pretrained(d), device


def _features(out):
    return out if hasattr(out, "float") else out.pooler_output  # transformers 5 returns an output object


def encode(paths, model, processor, device):
    import torch
    from PIL import Image
    out = []
    with torch.inference_mode():
        for s in range(0, len(paths), BATCH):
            images = [Image.open(p).convert("RGB") for p in paths[s:s + BATCH]]
            inputs = processor(images=images, return_tensors="pt").to(device)
            out.append(_features(model.get_image_features(**inputs.to(model.dtype))).float().cpu().numpy())
    m = np.vstack(out)
    return m / np.linalg.norm(m, axis=-1, keepdims=True).clip(min=1e-8)
