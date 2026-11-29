#!/usr/bin/env bash
# Clone cuSTINGER and stx-btree at the commits we use and apply our patch to cuSTINGER.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
DST="$HERE/third_party/custinger"
STX="$HERE/third_party/stx-btree"
if [[ ! -d "$DST/.git" ]]; then
  git clone https://github.com/cuStinger/cuStinger "$DST"
  git -C "$DST" checkout 4da3e99f5b0edc88d8737b56b8b559d699741b0c
fi
if [[ ! -d "$STX/.git" ]]; then
  git clone https://github.com/bingmann/stx-btree "$STX"
  git -C "$STX" checkout eff5e36975b62327755b2e05fd19c882ea6b4b0c
fi
if git -C "$DST" apply --check "$HERE/patches/custinger.patch" 2>/dev/null; then
  git -C "$DST" apply "$HERE/patches/custinger.patch"
  echo "patched $DST"
else
  echo "$DST: patch already applied (or the tree differs); git -C $DST diff shows the changes"
fi
