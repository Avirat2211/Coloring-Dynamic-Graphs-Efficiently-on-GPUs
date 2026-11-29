#!/usr/bin/env bash
# Run the explore_experiment/ experiments. Needs tools/make_data.sh first (E2/E4 data).
#
# usage: tools/run_explore.sh [e2|e3|e4|e5|all]      (default: all)
#   e2  hidden update cost: every storage, --mode lvcu and --mode recompute, batch-size
#       sweep at 50% insertions (LiveJournal 1K..3M, YouTube 1K..1M)
#   e3  read path: --scan-every 1 on lj_mix, lj_del (Part 2 streams) and dense_mix
#   e4  hub-skewed streams (data/*/*_hub_*) on every storage (+ scan every 5 batches),
#       and Part 2's lvcu_compact with and without the Delta/2 color trigger on hub_del
#   e5  paper-faithful setup on CSR: warp vs thread per vertex, device vs unified memory
# env: REPEATS (default 2; e5 uses 3)
#
# Output: results/<e2|e3|e4|e5>/<config>/<variant>.<run>.csv; finished runs are skipped.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
TOP="$HERE/.."
B="$HERE/build"
RES="$HERE/results"
REPEATS=${REPEATS:-2}
WHAT=${1:-all}
YT="$TOP/lvcu/data/youtube/youtube.graph"
LJ="$TOP/lvcu/data/livejournal/livejournal.graph"

# storage variants: name -> "binary args"
declare -A VAR=(
  [meerkat]="$B/xe_meerkat"
  [csr]="$B/xe_csr --csr-update merge"
  [csr_rebuild]="$B/xe_csr --csr-update rebuild"
  [hornet]="$B/xe_hornet"
  [custinger]="$B/xe_custinger"
)
STORAGES="meerkat csr csr_rebuild hornet custinger"

FAILED=0
run() { # run <csv> <graph> <prefix> <batches> <binary and args...>
  local CSV=$1 G=$2 P=$3 NB=$4
  shift 4
  [[ -s "$CSV" ]] && grep -q '^# final_coloring' "$CSV" && return 0
  mkdir -p "$(dirname "$CSV")"
  local T0=$SECONDS
  if ! "$@" "$G" "$P" "$NB" > "$CSV.tmp" 2> "$CSV.err"; then
    echo "   FAILED: $* $P (see $CSV.err)"
    FAILED=$((FAILED + 1))
    return 0
  fi
  mv "$CSV.tmp" "$CSV"
  [[ -s "$CSV.err" ]] || rm -f "$CSV.err"
  printf '   %-40s %4ds\n' "$(basename "$(dirname "$CSV")")/$(basename "$CSV")" $((SECONDS - T0))
}
# run_xe <csv> <graph> <prefix> <batches> <variant> [extra args]
run_xe() {
  local CSV=$1 G=$2 P=$3 NB=$4 V=$5
  shift 5
  local -a CMD
  read -r -a CMD <<< "${VAR[$V]}"
  # the binary takes positional arguments first; options may follow them
  [[ -s "$CSV" ]] && grep -q '^# final_coloring' "$CSV" && return 0
  mkdir -p "$(dirname "$CSV")"
  local T0=$SECONDS
  if ! "${CMD[0]}" "$G" "$P" "$NB" "${CMD[@]:1}" "$@" > "$CSV.tmp" 2> "$CSV.err"; then
    echo "   FAILED: $V $* $P (see $CSV.err)"
    FAILED=$((FAILED + 1))
    return 0
  fi
  mv "$CSV.tmp" "$CSV"
  [[ -s "$CSV.err" ]] || rm -f "$CSV.err"
  printf '   %-40s %4ds\n' "$(basename "$(dirname "$CSV")")/$(basename "$CSV")" $((SECONDS - T0))
}

prefix_for() { # prefix_for <graph-name> <size>
  local G=$1 S=$2
  if [[ -f "$TOP/lvcu/data/$G/${G}_${S}_50.batch.9" ]]; then
    echo "$TOP/lvcu/data/$G/${G}_${S}_50"
  else
    echo "$HERE/data/$G/${G}_${S}_50"
  fi
}

if [[ $WHAT == e2 || $WHAT == all ]]; then
  for SPEC in "youtube 1000" "youtube 10000" "youtube 100000" "youtube 1000000" \
              "livejournal 1000" "livejournal 10000" "livejournal 100000" "livejournal 1000000" \
              "livejournal 3000000"; do
    read -r G S <<< "$SPEC"
    GF="$TOP/lvcu/data/$G/$G.graph"
    P=$(prefix_for "$G" "$S")
    for ((R = 1; R <= REPEATS; R++)); do
      echo ">> e2 ${G}_${S} run $R"
      for V in $STORAGES; do
        for M in lvcu recompute; do
          run_xe "$RES/e2/${G}_${S}/${V}_${M}.$R.csv" "$GF" "$P" 10 "$V" --mode "$M"
        done
      done
    done
  done
fi

if [[ $WHAT == e3 || $WHAT == all ]]; then
  for SPEC in "lj_mix $LJ $TOP/lvcu_compact/data/livejournal/lj_mix 30" \
              "lj_del $LJ $TOP/lvcu_compact/data/livejournal/lj_del 30" \
              "dense_mix $TOP/lvcu/data/dense.graph $TOP/lvcu_compact/data/small/dense_mix 40"; do
    read -r NAME GF P NB <<< "$SPEC"
    echo ">> e3 $NAME"
    for V in meerkat csr hornet custinger; do
      run_xe "$RES/e3/$NAME/$V.1.csv" "$GF" "$P" "$NB" "$V" --scan-every 1
    done
  done
fi

if [[ $WHAT == e4 || $WHAT == all ]]; then
  for SPEC in "yt_hub_del $YT youtube" "yt_hub_ins $YT youtube" "yt_hub_mix $YT youtube" \
              "lj_hub_del $LJ livejournal" "lj_hub_ins $LJ livejournal" "lj_hub_mix $LJ livejournal"; do
    read -r NAME GF G <<< "$SPEC"
    P="$HERE/data/$G/$NAME"
    for ((R = 1; R <= REPEATS; R++)); do
      echo ">> e4 $NAME run $R"
      for V in meerkat csr hornet custinger; do
        run_xe "$RES/e4/$NAME/$V.$R.csv" "$GF" "$P" 10 "$V" --scan-every 5 --compare-static
      done
    done
  done
  # Part 2 color compaction on the hub-deletion streams: none vs the Delta/2 trigger.
  for SPEC in "yt_hub_del $YT youtube" "lj_hub_del $LJ livejournal"; do
    read -r NAME GF G <<< "$SPEC"
    for ((R = 1; R <= REPEATS; R++)); do
      echo ">> e4 compaction $NAME run $R"
      run "$RES/e4_compact/$NAME/none.$R.csv" "$GF" "$HERE/data/$G/$NAME" 10 \
        "$TOP/lvcu_compact/build/lvcu_compact" --compare-static
      run "$RES/e4_compact/$NAME/maxdeg.$R.csv" "$GF" "$HERE/data/$G/$NAME" 10 \
        "$TOP/lvcu_compact/build/lvcu_compact" --compare-static --color-trigger maxdeg
      run "$RES/e4_compact/$NAME/avgdeg.$R.csv" "$GF" "$HERE/data/$G/$NAME" 10 \
        "$TOP/lvcu_compact/build/lvcu_compact" --compare-static --color-trigger avgdeg
    done
  done
fi

if [[ $WHAT == e5 || $WHAT == all ]]; then
  R5=${REPEATS_E5:-3}
  for SPEC in "youtube_100000_50 $YT $TOP/lvcu/data/youtube/youtube_100000_50" \
              "livejournal_100000_50 $LJ $TOP/lvcu/data/livejournal/livejournal_100000_50" \
              "livejournal_1000000_50 $LJ $TOP/lvcu/data/livejournal/livejournal_1000000_50"; do
    read -r NAME GF P <<< "$SPEC"
    for ((R = 1; R <= R5; R++)); do
      echo ">> e5 $NAME run $R"
      run_xe "$RES/e5/$NAME/warp_device.$R.csv" "$GF" "$P" 10 csr
      run_xe "$RES/e5/$NAME/thread_device.$R.csv" "$GF" "$P" 10 csr --kernels thread
      run_xe "$RES/e5/$NAME/warp_um.$R.csv" "$GF" "$P" 10 csr --um
      run_xe "$RES/e5/$NAME/warp_um_prefetch.$R.csv" "$GF" "$P" 10 csr --um --prefetch
      run_xe "$RES/e5/$NAME/thread_um.$R.csv" "$GF" "$P" 10 csr --kernels thread --um
    done
  done
fi

echo "done; failed runs: $FAILED"
