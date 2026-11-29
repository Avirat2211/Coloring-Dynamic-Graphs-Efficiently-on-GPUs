#!/usr/bin/env bash
# Fetch the third-party graph libraries and build every binary.
# Needs CUDA 11+ (tested with 13.1), CMake 3.18+, git and a C++17 host compiler.
#
# usage: scripts/build_all.sh
# env:   POOL=16   Meerkat slab pool in super blocks (16 = about 1 GB, used for all
#                  results here on a 4 GB GPU; Meerkat's default is 48 = about 3 GB)
#        ARCH=86   CUDA architecture (default: the GPU in this machine)
#        JOBS=8    parallel build jobs
#
# Steps:
#   1. Meerkat (git submodule) and its SlabHash submodule; GitHub ssh URLs are rewritten
#      to https so no ssh key is needed. Meerkat itself is not modified.
#   2. Hornet and cuSTINGER are cloned at the commits we used, and our patches are applied
#      (lvcu_hornet/tools/fetch_hornet.sh, lvcu_custinger/tools/fetch_custinger.sh).
#   3. CMake builds: lvcu, lvcu_compact, lvcu_csr, lvcu_hornet, lvcu_custinger,
#      explore_experiment.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
POOL=${POOL:-16}
JOBS=${JOBS:-$(nproc 2> /dev/null || echo 4)}
ARCH_ARG=()
[[ -n ${ARCH:-} ]] && ARCH_ARG=("-DCMAKE_CUDA_ARCHITECTURES=$ARCH")

echo ">> Meerkat + SlabHash"
git -C "$ROOT" -c 'url.https://github.com/.insteadOf=git@github.com:' \
  submodule update --init Meerkat
git -C "$ROOT/Meerkat" -c 'url.https://github.com/.insteadOf=git@github.com:' \
  submodule update --init --recursive SlabHash

echo ">> Hornet and cuSTINGER (clone + patch)"
"$ROOT/lvcu_hornet/tools/fetch_hornet.sh"
"$ROOT/lvcu_custinger/tools/fetch_custinger.sh"

build() { # build <folder> [extra cmake args...]
  local D=$1
  shift
  echo ">> building $D"
  cmake -S "$ROOT/$D" -B "$ROOT/$D/build" "${ARCH_ARG[@]}" "$@"
  cmake --build "$ROOT/$D/build" -j "$JOBS"
}

build lvcu -DLVCU_ALLOC_SUPERBLOCKS="$POOL"
build lvcu_compact -DLVCU_ALLOC_SUPERBLOCKS="$POOL"
build lvcu_csr
build lvcu_hornet
build lvcu_custinger
build explore_experiment -DLVCU_ALLOC_SUPERBLOCKS="$POOL"

echo "binaries:"
for F in lvcu/build/lvcu_meerkat lvcu_compact/build/lvcu_compact lvcu_csr/build/lvcu_csr \
         lvcu_hornet/build/lvcu_hornet lvcu_custinger/build/lvcu_custinger \
         explore_experiment/build/xe_meerkat explore_experiment/build/xe_csr \
         explore_experiment/build/xe_hornet explore_experiment/build/xe_custinger; do
  if [[ -x "$ROOT/$F" ]]; then echo "  ok       $F"; else echo "  MISSING  $F"; fi
done
