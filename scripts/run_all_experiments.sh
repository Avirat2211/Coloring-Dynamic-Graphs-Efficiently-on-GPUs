#!/usr/bin/env bash
# Re-run every experiment and regenerate all tables and figures.
# Needs scripts/build_all.sh and scripts/get_data.sh first. Finished runs are skipped,
# so the script can be stopped and restarted.
#
# On an RTX 3050 Laptop GPU (4 GB), E1 takes about 1 hour and E2-E5 about 1.5 hours.
#
# usage: scripts/run_all_experiments.sh [part1|part2|e1|explore|summarize|all]   (default: all)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
WHAT=${1:-all}

if [[ $WHAT == part1 || $WHAT == all ]]; then
  # Part 1: LVCU on Meerkat, batch size x insertion % matrix -> lvcu/results/<graph>/
  # (the graphs and batches already exist after get_data.sh, so nothing is regenerated)
  cd "$ROOT/lvcu"
  for SPEC in "youtube com-youtube.ungraph.txt 100000 10000 100000" \
              "roadca roadNet-CA.txt 100000 10000 100000" \
              "livejournal com-lj.ungraph.txt 1000000 10000 100000 1000000"; do
    read -r G SNAP LAST SIZES <<< "$SPEC"
    [[ -s results/$G/lvcu_meerkat_${LAST}_75.csv ]] && continue
    SIZES="$SIZES" tools/run_experiments.sh "data/snap/$SNAP" "$G" build/lvcu_meerkat --compare-static --verify
  done
fi

if [[ $WHAT == part2 || $WHAT == all ]]; then
  # Part 2: color and storage compaction variants -> lvcu_compact/results/<stream>/
  cd "$ROOT/lvcu_compact"
  YT=../lvcu/data/youtube/youtube.graph
  LJ=../lvcu/data/livejournal/livejournal.graph
  [[ -s results/yt_del/combined.3.csv ]] || REPEATS=3 tools/run_compact.sh "$YT" data/youtube/yt_del 25 results/yt_del
  [[ -s results/yt_mix/combined.3.csv ]] || REPEATS=3 tools/run_compact.sh "$YT" data/youtube/yt_mix 30 results/yt_mix
  [[ -s results/lj_del/combined.3.csv ]] || REPEATS=3 tools/run_compact.sh "$LJ" data/livejournal/lj_del 30 results/lj_del
  [[ -s results/lj_mix/combined.3.csv ]] || REPEATS=3 tools/run_compact.sh "$LJ" data/livejournal/lj_mix 30 results/lj_mix
fi

if [[ $WHAT == e1 || $WHAT == all ]]; then
  REPEATS=3 "$ROOT/storage_compare/run_all.sh" all
fi

if [[ $WHAT == explore || $WHAT == all ]]; then
  REPEATS=2 "$ROOT/explore_experiment/tools/run_explore.sh" all
fi

if [[ $WHAT == summarize || $WHAT == all ]]; then
  cd "$ROOT"
  python3 lvcu/tools/summarize.py lvcu/results/youtube lvcu/results/roadca lvcu/results/livejournal \
    > lvcu/results/tables.md
  python3 lvcu_compact/tools/summarize_compact.py lvcu_compact/results/yt_del lvcu_compact/results/yt_mix \
    lvcu_compact/results/lj_del lvcu_compact/results/lj_mix > lvcu_compact/results/tables.md
  python3 storage_compare/summarize.py > storage_compare/tables.md
  python3 explore_experiment/tools/summarize_explore.py > explore_experiment/tables.md
  echo "tables: lvcu/results/tables.md, lvcu_compact/results/tables.md, storage_compare/tables.md, explore_experiment/tables.md"
fi
