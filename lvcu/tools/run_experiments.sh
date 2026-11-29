#!/usr/bin/env bash
# Generate batch sets for one graph and run an LVCU binary over the
# (batch size x insertion %) matrix. CSV output goes to results/<name>/.
#
# usage: tools/run_experiments.sh <edge-list> <name> [binary] [extra binary args...]
#   env: SIZES="10000 100000 1000000" PCTS="25 50 75" BATCHES=10 SEED=1
# example:
#   tools/run_experiments.sh data/snap/com-youtube.ungraph.txt youtube build/lvcu_meerkat --verify
set -euo pipefail

INPUT=${1:?edge list}
NAME=${2:?name}
BIN=${3:-build/lvcu_meerkat}
shift $(( $# >= 3 ? 3 : $# ))
SIZES=${SIZES:-"10000 100000 1000000"}
PCTS=${PCTS:-"25 50 75"}
BATCHES=${BATCHES:-10}
SEED=${SEED:-1}

HERE=$(cd "$(dirname "$0")/.." && pwd)
DATA="$HERE/data/$NAME"
OUT="$HERE/results/$NAME"
mkdir -p "$DATA" "$OUT"

if [[ ! -f "$DATA/$NAME.graph" ]]; then
  python3 "$HERE/tools/gen_batches.py" --input "$INPUT" --out "$DATA/$NAME" --batches 0
fi

for S in $SIZES; do
  for P in $PCTS; do
    PREFIX="$DATA/${NAME}_${S}_${P}"
    if [[ ! -f "$PREFIX.batch.$((BATCHES - 1))" ]]; then
      python3 "$HERE/tools/gen_batches.py" --input "$DATA/$NAME.graph" --out "$PREFIX" \
        --batches "$BATCHES" --batch-size "$S" --ins-pct "$P" --seed "$SEED"
    fi
    CSV="$OUT/$(basename "$BIN")_${S}_${P}.csv"
    echo ">> $BIN $NAME size=$S ins=$P%  ->  $CSV"
    "$HERE/$BIN" "$DATA/$NAME.graph" "$PREFIX" "$BATCHES" "$@" | tee "$CSV" | grep -E "^#|FAIL" || true
  done
done
