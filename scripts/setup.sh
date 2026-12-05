#!/usr/bin/env bash
# Linux/macOS setup, run from the repo root:  bash scripts/setup.sh [--bundle-zip PATH] [--raw-from DIR]
# Same steps as setup.ps1. Stops at the first failing step. Export S2_DATA first to keep the data outside the repo.
set -euo pipefail
BUNDLE_ZIP=""; RAW_FROM=""
while [ $# -gt 0 ]; do
  case "$1" in
    --bundle-zip) BUNDLE_ZIP="$2"; shift 2 ;;
    --raw-from) RAW_FROM="$2"; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
step() { echo; echo "== $1"; shift; "$@"; }
PY=.venv/bin/python; QPY=.venv-qwen/bin/python
[ -x "$PY" ] || step "main venv (.venv)" python3.11 -m venv .venv
step "main packages" "$PY" -m pip install -r requirements.txt
[ -x "$QPY" ] || step "Qwen venv (.venv-qwen)" python3.11 -m venv .venv-qwen
step "Qwen packages" "$QPY" -m pip install -r requirements-qwen.txt
if [ -n "$BUNDLE_ZIP" ]; then step "bundle" "$PY" scripts/fetch_bundle.py --zip "$BUNDLE_ZIP"; else step "bundle" "$PY" scripts/fetch_bundle.py; fi
echo "CONCH is gated: request access at https://huggingface.co/MahmoodLab/CONCH and log in (hf auth login) before this step."
step "models" "$PY" scripts/download_models.py
if [ -n "$RAW_FROM" ]; then
  step "datasets" "$PY" scripts/download_data.py --accept-licences --from "$RAW_FROM"
else
  "$PY" scripts/download_data.py || true
  read -r -p "Accept the PathVQA and ARCH terms printed above? (yes/no) " ok
  [ "$ok" = "yes" ] || { echo "licences not accepted"; exit 1; }
  step "datasets" "$PY" scripts/download_data.py --accept-licences
fi
step "Library B" "$PY" scripts/build_library.py
"$PY" app/make_token.py --check >/dev/null 2>&1 || step "token" "$PY" app/make_token.py
step "check" "$PY" scripts/check_setup.py
echo; echo "Setup complete. Start the GPU notebook (app/gpu), then: $PY app/backend/server.py --approve-g1-origin <tunnel URL> --g1-url <tunnel URL>"
