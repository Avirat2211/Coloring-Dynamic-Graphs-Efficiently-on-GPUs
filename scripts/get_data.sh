#!/usr/bin/env bash
# Download the SNAP graphs and generate every update stream used in the experiments.
# CPU only; needs python3 with numpy, plus curl (or wget) and gunzip.
#
# usage: scripts/get_data.sh [graphs|matrix|streams|explore|all]   (default: all)
#   graphs   download com-YouTube, roadNet-CA, com-LiveJournal and convert them to
#            lvcu/data/<g>/<g>.graph (symmetrized, deduplicated, relabeled 0..n-1)
#   matrix   Part 1 / E1 batches: 10 batches x {10K,100K(,1M for LiveJournal)} changes
#            x {25,50,75}% insertions -> lvcu/data/<g>/<g>_<size>_<pct>.batch.<i>
#   streams  Part 2 streams (30 x 1M on LiveJournal, 25-30 x 100K on YouTube)
#            -> lvcu_compact/data/<g>/{yt,lj}_{del,mix}.batch.<i>
#   explore  E2 extra batch sizes and E4 hub-skewed streams -> explore_experiment/data/
#
# All generators are seeded, so the files are identical to the ones the results in
# this repository were measured on. Existing outputs are skipped.
# Disk: about 6 GB in total, most of it LiveJournal batches.
#
# The small synthetic sets used by --verify (lvcu/data/tiny*, lvcu/data/dense*,
# lvcu_compact/data/small/) are committed to the repository and are not regenerated.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
GEN="$ROOT/lvcu/tools/gen_batches.py"
WHAT=${1:-all}

fetch() { # fetch <url> <dest>
  [[ -f "$2" ]] && return 0
  mkdir -p "$(dirname "$2")"
  echo ">> downloading $1"
  if command -v curl > /dev/null; then
    curl -fL --retry 3 -o "$2.gz.part" "$1"
  else
    wget -O "$2.gz.part" "$1"
  fi
  gunzip -c "$2.gz.part" > "$2.part" && mv "$2.part" "$2" && rm -f "$2.gz.part"
}

graph() { # graph <name> <snap-file>
  local G=$1 SNAP=$2
  local OUT="$ROOT/lvcu/data/$G/$G"
  [[ -f "$OUT.graph" ]] && return 0
  mkdir -p "$(dirname "$OUT")"
  python3 "$GEN" --input "$SNAP" --out "$OUT" --batches 0
}

batches() { # batches <graph-file> <out-prefix> <num> <size> <ins-pct> <seed>
  [[ -f "$2.batch.$(($3 - 1))" ]] && return 0
  mkdir -p "$(dirname "$2")"
  python3 "$GEN" --input "$1" --out "$2" --batches "$3" --batch-size "$4" --ins-pct "$5" --seed "$6"
}

SNAPDIR="$ROOT/lvcu/data/snap"
YT="$ROOT/lvcu/data/youtube/youtube.graph"
RC="$ROOT/lvcu/data/roadca/roadca.graph"
LJ="$ROOT/lvcu/data/livejournal/livejournal.graph"

if [[ $WHAT == graphs || $WHAT == all ]]; then
  fetch https://snap.stanford.edu/data/bigdata/communities/com-youtube.ungraph.txt.gz "$SNAPDIR/com-youtube.ungraph.txt"
  fetch https://snap.stanford.edu/data/roadNet-CA.txt.gz "$SNAPDIR/roadNet-CA.txt"
  fetch https://snap.stanford.edu/data/bigdata/communities/com-lj.ungraph.txt.gz "$SNAPDIR/com-lj.ungraph.txt"
  graph youtube "$SNAPDIR/com-youtube.ungraph.txt"
  graph roadca "$SNAPDIR/roadNet-CA.txt"
  graph livejournal "$SNAPDIR/com-lj.ungraph.txt"
fi

if [[ $WHAT == matrix || $WHAT == all ]]; then
  # Same as lvcu/tools/run_experiments.sh: seed 1 for every configuration.
  for SPEC in "youtube $YT 10000 100000" "roadca $RC 10000 100000" \
              "livejournal $LJ 10000 100000 1000000"; do
    read -r G GF SIZES <<< "$SPEC"
    for S in $SIZES; do
      for P in 25 50 75; do
        batches "$GF" "$ROOT/lvcu/data/$G/${G}_${S}_${P}" 10 "$S" "$P" 1
      done
    done
  done
fi

if [[ $WHAT == streams || $WHAT == all ]]; then
  # Seeds as in lvcu_compact/README.md.
  D="$ROOT/lvcu_compact/data"
  batches "$YT" "$D/youtube/yt_del" 25 100000 0 21
  batches "$YT" "$D/youtube/yt_mix" 30 100000 50 22
  batches "$LJ" "$D/livejournal/lj_del" 30 1000000 0 11
  batches "$LJ" "$D/livejournal/lj_mix" 30 1000000 50 12
fi

if [[ $WHAT == explore || $WHAT == all ]]; then
  "$ROOT/explore_experiment/tools/make_data.sh"
fi

echo "data ready"
