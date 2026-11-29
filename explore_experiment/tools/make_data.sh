#!/usr/bin/env bash
# Generate the extra update streams of explore_experiment/ into data/ (CPU only).
# The graphs and the Part 1/2 streams are reused from ../lvcu/data and ../lvcu_compact/data.
#   E2: more batch sizes at 50% insertions, for the batch-size sweep
#       (LiveJournal 1K and 3M; YouTube 1K and 1M; 10K/100K/1M come from ../lvcu/data)
#   E4: hub-skewed streams (tools/gen_skewed.py)
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
GEN="$HERE/../lvcu/tools/gen_batches.py"
SKEW="$HERE/tools/gen_skewed.py"
YT="$HERE/../lvcu/data/youtube/youtube.graph"
LJ="$HERE/../lvcu/data/livejournal/livejournal.graph"
mkdir -p "$HERE/data/youtube" "$HERE/data/livejournal"

gen() { # gen <graph> <out-prefix> <batch-size> <seed>
  [[ -f "$2.batch.9" ]] && return 0
  python3 "$GEN" --input "$1" --out "$2" --batches 10 --batch-size "$3" --ins-pct 50 --seed "$4"
}
skew() { # skew <graph> <out-prefix> <mode> <batch-size> <seed>
  [[ -f "$2.batch.9" ]] && return 0
  python3 "$SKEW" --graph "$1" --out "$2" --mode "$3" --batches 10 --batch-size "$4" --seed "$5"
}

gen "$YT" "$HERE/data/youtube/youtube_1000_50" 1000 31
gen "$YT" "$HERE/data/youtube/youtube_1000000_50" 1000000 32
gen "$LJ" "$HERE/data/livejournal/livejournal_1000_50" 1000 33
gen "$LJ" "$HERE/data/livejournal/livejournal_3000000_50" 3000000 34

skew "$YT" "$HERE/data/youtube/yt_hub_del" hub_del 100000 41
skew "$YT" "$HERE/data/youtube/yt_hub_ins" hub_ins 100000 42
skew "$YT" "$HERE/data/youtube/yt_hub_mix" hub_mix 100000 43
skew "$LJ" "$HERE/data/livejournal/lj_hub_del" hub_del 1000000 44
skew "$LJ" "$HERE/data/livejournal/lj_hub_ins" hub_ins 1000000 45
skew "$LJ" "$HERE/data/livejournal/lj_hub_mix" hub_mix 1000000 46
echo "data done"
