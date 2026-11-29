#!/usr/bin/env bash
# Correctness smoke test: run every binary with --verify on the small committed graphs.
# --verify checks after every batch that no edge has same-colored endpoints (host and
# GPU), that degrees match a host reference, and (for all storages except the Part 1
# Meerkat binary) that every neighbor set read through the storage view matches the
# reference. A binary exits non-zero on the first failure.
#
# usage: scripts/verify_small.sh        (after scripts/build_all.sh; takes about a minute)
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
D="$ROOT/lvcu/data"
SETS=("tiny 20" "tiny_del 10" "tiny_ins 10" "dense 10")

RUNS=(
  "lvcu/build/lvcu_meerkat"
  "lvcu_compact/build/lvcu_compact"
  "lvcu_compact/build/lvcu_compact --color-trigger every:2 --storage-trigger dead-half"
  "lvcu_csr/build/lvcu_csr --csr-update merge"
  "lvcu_csr/build/lvcu_csr --csr-update rebuild"
  "lvcu_hornet/build/lvcu_hornet"
  "lvcu_custinger/build/lvcu_custinger"
  "explore_experiment/build/xe_csr --kernels thread"
)

PASS=0
FAIL=0
for R in "${RUNS[@]}"; do
  read -r -a CMD <<< "$R"
  BIN="$ROOT/${CMD[0]}"
  if [[ ! -x $BIN ]]; then
    echo "skip  ${CMD[0]} (not built)"
    continue
  fi
  for S in "${SETS[@]}"; do
    read -r NAME NB <<< "$S"
    if "$BIN" "$D/$NAME.graph" "$D/$NAME" "$NB" --verify "${CMD[@]:1}" > /dev/null 2>&1; then
      PASS=$((PASS + 1))
      printf 'ok    %-70s %s\n' "$R" "$NAME"
    else
      FAIL=$((FAIL + 1))
      printf 'FAIL  %-70s %s\n' "$R" "$NAME"
    fi
  done
done
echo "passed: $PASS  failed: $FAIL"
[[ $FAIL -eq 0 ]]
