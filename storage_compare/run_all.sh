#!/usr/bin/env bash
# Run the same LVCU tests on every graph storage, on the same batch files.
#
# usage: storage_compare/run_all.sh [matrix|streams|dedup|all]     (default: all)
#   matrix   Part 1 matrix: graph x batch size x insertion % (10 batches each)
#   streams  Part 2 streams: yt_del, yt_mix, lj_del, lj_mix (25-30 batches)
#   dedup    Hornet with removeGraphDuplicates on (LiveJournal, 50% insertions)
# env: REPEATS=3             runs per configuration (GPU coloring is not deterministic)
#      BACKENDS="meerkat csr csr_rebuild hornet custinger"
#      GRAPHS="youtube roadca livejournal"
#
# Backends are interleaved inside every configuration and repetition, so slow drifts
# (GPU clocks, temperature) hit all of them alike. Finished CSVs are skipped, so the
# script can be stopped and restarted. Every run ends with a from-scratch coloring of
# the final graph (--compare-static), as in Parts 1 and 2.
#
# Output: storage_compare/results/<matrix|streams>/<config>/<backend>.<run>.csv
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT="$ROOT/storage_compare/results"
REPEATS=${REPEATS:-3}
BACKENDS=${BACKENDS:-"meerkat csr csr_rebuild hornet custinger"}
GRAPHS=${GRAPHS:-"youtube roadca livejournal"}
WHAT=${1:-all}

declare -A BIN=(
  [meerkat]="$ROOT/lvcu/build/lvcu_meerkat"           # Part 1 binary, unchanged
  [csr]="$ROOT/lvcu_csr/build/lvcu_csr"
  [csr_rebuild]="$ROOT/lvcu_csr/build/lvcu_csr"
  [hornet]="$ROOT/lvcu_hornet/build/lvcu_hornet"
  [hornet_dedup]="$ROOT/lvcu_hornet/build/lvcu_hornet"
  [custinger]="$ROOT/lvcu_custinger/build/lvcu_custinger"
)
declare -A ARGS=(
  [meerkat]="" [csr]="--csr-update merge" [csr_rebuild]="--csr-update rebuild"
  [hornet]="" [hornet_dedup]="--dedup" [custinger]=""
)
declare -A SIZES=([youtube]="10000 100000" [roadca]="10000 100000" [livejournal]="10000 100000 1000000")

FAILED=0
run() { # run <backend> <graph> <batch-prefix> <num-batches> <csv>
  local B=$1 G=$2 P=$3 NB=$4 CSV=$5
  [[ -s "$CSV" ]] && grep -q '^# from_scratch' "$CSV" && return 0
  mkdir -p "$(dirname "$CSV")"
  local T0=$SECONDS
  # shellcheck disable=SC2086
  if ! "${BIN[$B]}" "$G" "$P" "$NB" --compare-static ${ARGS[$B]} > "$CSV.tmp" 2> "$CSV.err"; then
    echo "   FAILED: $B $P (see $CSV.err)"
    FAILED=$((FAILED + 1))
    return 0
  fi
  mv "$CSV.tmp" "$CSV"
  [[ -s "$CSV.err" ]] || rm -f "$CSV.err"
  printf '   %-12s %3ds  %s\n' "$B" $((SECONDS - T0)) "$(grep '^# final_coloring' "$CSV" | sed 's/^# //')"
}

if [[ $WHAT == matrix || $WHAT == all ]]; then
  for G in $GRAPHS; do
    for S in ${SIZES[$G]}; do
      for P in 25 50 75; do
        CFG="${G}_${S}_${P}"
        for ((R = 1; R <= REPEATS; R++)); do
          echo ">> matrix $CFG run $R"
          for B in $BACKENDS; do
            run "$B" "$ROOT/lvcu/data/$G/$G.graph" "$ROOT/lvcu/data/$G/$CFG" 10 "$OUT/matrix/$CFG/$B.$R.csv"
          done
        done
      done
    done
  done
fi

if [[ $WHAT == streams || $WHAT == all ]]; then
  for SPEC in "yt_del youtube 25" "yt_mix youtube 30" "lj_del livejournal 30" "lj_mix livejournal 30"; do
    read -r ST G NB <<< "$SPEC"
    for ((R = 1; R <= REPEATS; R++)); do
      echo ">> stream $ST run $R"
      for B in $BACKENDS; do
        run "$B" "$ROOT/lvcu/data/$G/$G.graph" "$ROOT/lvcu_compact/data/$G/$ST" "$NB" "$OUT/streams/$ST/$B.$R.csv"
      done
    done
  done
fi

if [[ $WHAT == dedup || $WHAT == all ]]; then
  for S in 10000 100000 1000000; do
    CFG="livejournal_${S}_50"
    for ((R = 1; R <= REPEATS; R++)); do
      echo ">> dedup $CFG run $R"
      run hornet_dedup "$ROOT/lvcu/data/livejournal/livejournal.graph" "$ROOT/lvcu/data/livejournal/$CFG" 10 \
        "$OUT/matrix/$CFG/hornet_dedup.$R.csv"
    done
  done
fi

echo "done; failed runs: $FAILED"
