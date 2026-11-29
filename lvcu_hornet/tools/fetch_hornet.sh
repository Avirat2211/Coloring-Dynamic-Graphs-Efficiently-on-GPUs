#!/usr/bin/env bash
# Clone Hornet at the commit we use and apply our CUDA 13 / bug-fix patch.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
DST="$HERE/third_party/hornet"
if [[ ! -d "$DST/.git" ]]; then
  git clone https://github.com/hornet-gt/hornet "$DST"
  git -C "$DST" checkout 2441ccabd44a09dbf16f521dbd0bc856ab5001f8
fi
if git -C "$DST" apply --check "$HERE/patches/hornet.patch" 2>/dev/null; then
  git -C "$DST" apply "$HERE/patches/hornet.patch"
  echo "patched $DST"
else
  echo "$DST: patch already applied (or the tree differs); git -C $DST diff shows the changes"
fi
