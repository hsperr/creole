#!/usr/bin/env bash
# Download Creole's two weight files from Hugging Face into weights/ and check them.
set -euo pipefail
REPO="${CREOLE_HF_REPO:-hsperr/creole}"
cd "$(dirname "$0")/.."
command -v hf >/dev/null || python -m pip install -q "huggingface_hub[cli]"
hf download "$REPO" --repo-type model --local-dir weights \
  --include creole_bid_rl2_s4500.pt --include creole_belief_m2_s61962.pt
shasum -a 256 -c <<'SUMS'
b4fb42d7d302e5d106e205da751d0b4cf7f597ba375b75ecfa115ae443b41c3e  weights/creole_bid_rl2_s4500.pt
00e49d20a864abad34563ca8e1e260cef95c698458e11ba12b627a0c2e5f0577  weights/creole_belief_m2_s61962.pt
SUMS
