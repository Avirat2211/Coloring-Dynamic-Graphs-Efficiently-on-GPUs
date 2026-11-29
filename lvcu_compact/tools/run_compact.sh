#!/usr/bin/env bash
# Run the Part 2 variant matrix on one update stream; one CSV per variant.
#
# usage: tools/run_compact.sh <graph> <stream-prefix> <batches> <out-dir> [extra args for every run]
#   env: VARIANTS="part1 maxdeg ..."   run only these variants (default: all, in order)
#        REPEATS=3                     runs per variant (GPU coloring is not deterministic);
#                                      files are <out-dir>/<variant>.<run>.csv
# example:
#   tools/run_compact.sh ../lvcu/data/youtube/youtube.graph data/youtube/yt_del 25 results/yt_del
#
# Color variants keep storage as in Part 1; storage variants keep colors as in Part 1;
# "combined" turns both on. Every run ends with a from-scratch coloring of the final
# graph (--compare-static) as the color reference.
set -euo pipefail

GRAPH=${1:?graph file}
PREFIX=${2:?stream prefix}
NB=${3:?number of batches}
OUT=${4:?output dir}
shift 4

HERE=$(cd "$(dirname "$0")/.." && pwd)
BIN="$HERE/build/lvcu_compact"
mkdir -p "$OUT"

declare -A ARGS=(
  [part1]=""
  [maxdeg]="--color-trigger maxdeg"
  [maxdeg_recolor]="--color-trigger maxdeg --color-compaction recolor"
  [avgdeg]="--color-trigger avgdeg"
  [every1]="--color-trigger every:1"
  [every4]="--color-trigger every:4"
  [nopd_maxdeg]="--no-process-del --color-trigger maxdeg"
  [nopd_every4]="--no-process-del --color-trigger every:4"
  [st_none]="--storage-stats"
  [st_deghalf]="--storage-trigger deg-half --storage-stats"
  [st_deadhalf]="--storage-trigger dead-half --storage-stats"
  [st_deadhalf_shrink]="--storage-trigger dead-half --shrink-buckets --storage-stats"
  [combined]="--color-trigger maxdeg --storage-trigger dead-half --shrink-buckets"
)
ORDER="part1 maxdeg maxdeg_recolor avgdeg every1 every4 nopd_maxdeg nopd_every4 st_none st_deghalf st_deadhalf st_deadhalf_shrink combined"

REPEATS=${REPEATS:-1}
for V in ${VARIANTS:-$ORDER}; do
  [[ -v ARGS[$V] ]] || { echo "unknown variant $V" >&2; exit 2; }
  for ((R = 1; R <= REPEATS; R++)); do
    CSV="$OUT/$V.$R.csv"
    echo ">> $V (run $R): ${ARGS[$V]} $*"
    # shellcheck disable=SC2086
    "$BIN" "$GRAPH" "$PREFIX" "$NB" --compare-static ${ARGS[$V]} "$@" > "$CSV"
    grep -E '^# (final_coloring|from_scratch|storage_final|verify)' "$CSV" | sed 's/^/   /'
  done
done
