"""Every on-disk location in one place. Set S2_DATA to keep the data outside the repo (recommended when the repo sits in a synced folder such as OneDrive)."""

import hashlib
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.abspath(os.environ.get("S2_DATA") or os.path.join(REPO, "data"))

RAW = os.path.join(DATA, "raw")  # official downloads: PathVQA train parquet, ARCH zips
PATHVQA_RAW = os.path.join(RAW, "path-vqa")
ARCH_RAW = os.path.join(RAW, "arch")
BUNDLE = os.path.join(DATA, "bundle")  # unzipped release bundle: row IDs, vectors, fingerprints, manifest
LIBRARY = os.path.join(DATA, "library")  # built locally: images, captions, thumbnails
LIBRARY_TABLE = os.path.join(LIBRARY, "library_b.parquet")
IMAGES = os.path.join(LIBRARY, "images")
THUMBS = os.path.join(LIBRARY, "thumbs")
MODELS = os.path.join(DATA, "models")
CHROMA = os.path.join(DATA, "chroma")
APP = os.path.join(DATA, "app")  # run records, uploads, search log
SECRETS = os.path.join(DATA, "secrets")

VENV_QWEN_PY = os.environ.get("S2_QWEN_PY") or os.path.join(
    REPO, ".venv-qwen", "Scripts" if os.name == "nt" else "bin", "python.exe" if os.name == "nt" else "python")


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
