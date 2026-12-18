#!/bin/bash
# Clones the NTSCC code of Dai et al. (commit dd3c745) into implementation/jscc/NTSCC and applies our patch.
set -e
cd "$(dirname "$0")"
DST=implementation/jscc/NTSCC
if [ ! -d "$DST/.git" ]; then
  git clone ${NTSCC_URL:-https://github.com/wsxtyrdd/NTSCC_JSAC22} "$DST"
fi
git -C "$DST" checkout -q dd3c745
P=$(pwd)/third_party/ntscc_tgsscc.patch
if git -C "$DST" apply --check "$P" 2>/dev/null; then
  git -C "$DST" apply "$P"; echo "patch applied"
elif git -C "$DST" apply --check -R "$P" 2>/dev/null; then
  echo "patch already applied"
else
  echo "patch does not apply cleanly"; exit 1
fi
echo "NTSCC code ready in $DST."
echo "Next: download the pretrained 'NTSCC w/o z' models (see README, step 1.3)."
