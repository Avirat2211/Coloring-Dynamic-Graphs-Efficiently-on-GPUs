#!/usr/bin/env python3
"""Summarize the CSVs written by tools/run_compact.sh (one directory per stream).

usage: tools/summarize_compact.py results/<stream> [results/<stream> ...]

Files are <variant>.<run>.csv; numbers are averaged over the runs of a variant, and
colors in use also show the range over runs (the GPU coloring is not deterministic).
Two markdown tables per stream:
  colors : colors in use at the end vs a fresh coloring of the final graph, how often
           compaction ran, how many vertex colors changed, time per batch by phase
  storage: slab usage at the end and the time of the scan-bound LVCU kernels
Times are averages per batch in ms. "lvcu" = ProcessDel + ProcessIns + Resolve.
"""
import csv
import os
import re
import statistics
import sys
from collections import defaultdict

ORDER = ["part1", "maxdeg", "maxdeg_recolor", "avgdeg", "every1", "every4", "nopd_maxdeg", "nopd_every4",
         "st_none", "st_deghalf", "st_deadhalf", "st_deadhalf_shrink", "combined"]


def parse(path):
    meta = {}
    with open(path) as f:
        lines = f.read().splitlines()
    for line in lines:
        if line.startswith("#"):
            tag = line[2:].split()[0].rstrip(":").split("=")[0]
            for k, v in re.findall(r"(\w+)=([^\s,]+)", line):
                meta[f"{tag}.{k}"] = v
    body = [l for l in lines if not l.startswith("#") and l.strip()]
    rows = list(csv.DictReader(body)) if body else []
    return meta, rows


def per_batch(rows, *cols):
    return sum(sum(float(r[c]) for c in cols) for r in rows) / len(rows)


def total(rows, col):
    return sum(float(r[col]) for r in rows)


def mean(xs):
    return statistics.fmean(xs) if xs else float("nan")


def fmt_range(xs):
    if min(xs) == max(xs):
        return f"{xs[0]:.0f}"
    return f"{mean(xs):.1f} ({min(xs):.0f}-{max(xs):.0f})"


def summarize(d):
    runs = defaultdict(list)
    for f in os.listdir(d):
        m = re.fullmatch(r"(.+?)(?:\.(\d+))?\.csv", f)
        if not m:
            continue
        meta, rows = parse(os.path.join(d, f))
        if rows and "final_coloring.distinct" in meta:
            runs[m.group(1)].append((meta, rows))
    if not runs:
        return
    names = sorted(runs, key=lambda n: (ORDER.index(n) if n in ORDER else 99, n))
    g, r0 = runs[names[0]][0]
    print(f"\n## {os.path.basename(d.rstrip('/'))}  (n={g.get('graph.n')}, m: {g.get('graph.m')} -> "
          f"{r0[-1]['num_edges']}, max degree: {g.get('static_ms.max_deg')} -> {r0[-1]['max_deg']}, "
          f"{len(r0)} batches, {len(runs[names[0]])} run(s) per variant)\n")

    print("| variant | compactions | colors in use | max+1 | fresh | gap | LVCU recolors | changed by compaction "
          "| lvcu | storage | trigger | color | total/batch |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in names:
        rs = runs[n]
        dist = [int(m["final_coloring.distinct"]) for m, _ in rs]
        fresh = [int(m.get("from_scratch_on_final_graph.distinct", 0)) for m, _ in rs]
        gap = 100.0 * (mean(dist) - mean(fresh)) / mean(fresh) if mean(fresh) else float("nan")
        print(f"| {n} | {mean([total(r, 'color_compacted') for _, r in rs]):.0f} | {fmt_range(dist)} "
              f"| {mean([int(m['final_coloring.max_plus_one']) for m, _ in rs]):.1f} | {mean(fresh):.1f} "
              f"| {gap:+.0f}% | {mean([total(r, 'recolors') for _, r in rs]):.0f} "
              f"| {mean([total(r, 'compact_changed') for _, r in rs]):.0f} "
              f"| {mean([per_batch(r, 't_proc_del', 't_proc_ins', 't_resolve') for _, r in rs]):.3f} "
              f"| {mean([per_batch(r, 't_storage') for _, r in rs]):.3f} "
              f"| {mean([per_batch(r, 't_trigger') for _, r in rs]):.3f} "
              f"| {mean([per_batch(r, 't_color') for _, r in rs]):.3f} "
              f"| {mean([per_batch(r, 't_total') for _, r in rs]):.3f} |")

    st = [n for n in names if n.startswith("st_") or n == "combined"]
    if st:
        print("\n| variant | vertices compacted | shrunk | slabs freed | head slabs | chain slabs | pool used "
              "| tombstones | live | resolve | lvcu |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for n in st:
            rs = runs[n]
            def m_(key):
                return mean([float(m.get(key, "nan")) for m, _ in rs])
            print(f"| {n} | {m_('storage_compaction.vertices'):.0f} | {m_('storage_compaction.shrunk'):.0f} "
                  f"| {m_('storage_compaction.slabs_freed'):.0f} | {m_('storage_final.head_slabs'):.0f} "
                  f"| {m_('storage_final.chain_slabs'):.0f} | {m_('storage_final.pool_used'):.0f} "
                  f"| {m_('storage_final.tombstones'):.0f} | {m_('storage_final.live'):.0f} "
                  f"| {mean([per_batch(r, 't_resolve') for _, r in rs]):.3f} "
                  f"| {mean([per_batch(r, 't_proc_del', 't_proc_ins', 't_resolve') for _, r in rs]):.3f} |")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for d in sys.argv[1:]:
        summarize(d)


if __name__ == "__main__":
    main()
