"""CONCH image encoder (MahmoodLab/CONCH, pinned revision and code commit); unit-norm 512-d contrastive image vectors."""

import os

import numpy as np

from pipeline.models import MODELS, require

SPEC = {"model_name": "conch_ViT-B-16", "code": "git+https://github.com/Mahmoodlab/CONCH.git@141cc09c7d4ff33d8eda562bd75169b457f71a62",
        "image_vector": "model.encode_image(x, proj_contrast=True, normalize=True)", "revision": MODELS["conch"]["revision"]}
BATCH = 32


def load():
    try:
        from conch.open_clip_custom import create_model_from_pretrained
    except ImportError:
        raise SystemExit(f"conch package missing; pip install {SPEC['code']}")
    import torch
    path = os.path.join(require("conch"), MODELS["conch"]["weights"])
    model, preprocess = create_model_from_pretrained(SPEC["model_name"], path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval(), preprocess, device


def encode(paths, model, preprocess, device):
    import torch
    from PIL import Image
    out = []
    with torch.inference_mode():
        for s in range(0, len(paths), BATCH):
            x = torch.stack([preprocess(Image.open(p)) for p in paths[s:s + BATCH]]).to(device)
            out.append(model.encode_image(x, proj_contrast=True, normalize=True).float().cpu().numpy())
    return np.concatenate(out)
