"""Create the app's bearer tokens in data/secrets/; never prints them. Live (laptop + GPU) and stand-in tokens are separate.

Usage:  python app/make_token.py                       live token  data/secrets/app1_g1_token.txt
        python app/make_token.py --standin             dev token   data/secrets/app1_standin_dev_token.txt
        python app/make_token.py --check [--standin]   exit 0 if that token file exists and is valid
Both refuse to overwrite. Paste only the live token into the GPU notebook (open the file in a text editor).
"""

import argparse
import os
import secrets
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline.paths import SECRETS

PATH = os.path.join(SECRETS, "app1_g1_token.txt")
STANDIN_PATH = os.path.join(SECRETS, "app1_standin_dev_token.txt")


def read_token(path=PATH):
    if not os.path.exists(path):
        return None
    tok = open(path, encoding="utf-8").read().strip()
    return tok if len(tok) >= 32 else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--standin", action="store_true")
    a = ap.parse_args()
    path = STANDIN_PATH if a.standin else PATH
    if a.check:
        ok = read_token(path) is not None
        other = read_token(PATH if a.standin else STANDIN_PATH)
        distinct = other is None or other != read_token(path)
        print("token file:", "ok" if ok and distinct else "missing, too short or equal to the other token", f"({path})")
        sys.exit(0 if ok and distinct else 1)
    if os.path.exists(path):
        sys.exit(f"{path} exists; refusing to overwrite (delete it yourself to rotate the token)")
    os.makedirs(SECRETS, exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:
        f.write(secrets.token_urlsafe(32) + "\n")
    print(f"wrote a new {'stand-in development' if a.standin else 'live'} token to {path} (not shown)")
