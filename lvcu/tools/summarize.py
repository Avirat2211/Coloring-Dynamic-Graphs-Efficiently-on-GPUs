#!/usr/bin/env python3
"""Summarize LVCU result CSVs written by tools/run_experiments.sh.

usage: tools/summarize.py results/<name> [results/<name> ...]

Prints one markdown row per (batch size, insertion %) run, then one row per batch size
averaged over the insertion mixes. Times are per-batch averages in ms.
  graph   = t_graph_del + t_graph_ins           (storage update)
  lvcu    = t_proc_del + t_proc_ins + t_resolve (recoloring)
  scratch = static_ms of the initial from-scratch coloring
Colors: initial = from-scratch coloring of the input graph (max color + 1),
        final = after the last batch, as "colors in use (max color + 1)",
        fresh = from-scratch coloring of the final graph (needs --compare-static).
"""
import csv
import os
import re
import sys
from collections import defaultdict


def parse(path):
    lines = open(path).read().splitlines()
    meta = "\n".join(l for l in lines if l.startswith("#"))
    rows = list(csv.DictReader(l for l in lines if not l.startswith("#")))
    if not rows:
        return None

    def avg(*keys):
        return sum(sum(float(r[k]) for k in keys) for r in rows) / len(rows)

    def grab(pattern, cast=float):
        m = re.search(pattern, meta)
        return cast(m.group(1)) if m else None

    size, pct = (int(x) for x in re.findall(r"_(\d+)_(\d+)\.csv$", path)[0])
    graph, lvcu, total = avg("t_graph_del", "t_graph_ins"), avg("t_proc_del", "t_proc_ins", "t_resolve"), avg("t_total")
    return {
        "size": size, "pct": pct, "graph": graph, "lvcu": lvcu, "total": total,
        "scratch": grab(r"static_ms=([\d.]+) static_rounds"),
        "c0": grab(r"static_colors=(\d+)", int),
        "cmax": grab(r"final_coloring: max_plus_one=(\d+)", int) or int(rows[-1]["num_colors"]),
        "cused": grab(r"final_coloring: max_plus_one=\d+ distinct=(\d+)", int),
        "cfresh": grab(r"from_scratch_on_final_graph:.*distinct=(\d+)", int)
                  or grab(r"from_scratch_on_final_graph:.*colors=(\d+)", int),
        "mem": grab(r"gpu_mem_mib .*total=(\d+)", int),
        "peak": grab(r"build_peak=(\d+)", int),
        "verify": grab(r"verify=(\w+)", str),
    }


def fmt(x, spec):
    return "-" if x is None else format(x, spec)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for d in sys.argv[1:]:
        runs = [r for r in (parse(os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".csv")) if r]
        runs.sort(key=lambda r: (r["size"], r["pct"]))
        print(f"\n### {os.path.basename(os.path.normpath(d))}\n")
        print("| batch | ins % | graph ms | lvcu ms | total ms | graph share | scratch ms | speedup "
              "| colors initial | final used (max+1) | fresh on final | GPU MiB (peak) | verify |")
        print("|" + "---|" * 13)
        for r in runs:
            used = f"{fmt(r['cused'], 'd')} ({r['cmax']})"
            peak = max(x for x in (r["mem"], r["peak"], 0) if x is not None)  # build peak excludes LVCU state
            mem = f"{fmt(r['mem'], 'd')} ({peak or '-'})"
            print(f"| {r['size']} | {r['pct']} | {r['graph']:.3f} | {r['lvcu']:.3f} | {r['total']:.3f} "
                  f"| {100 * r['graph'] / r['total']:.0f}% | {fmt(r['scratch'], '.1f')} "
                  f"| {fmt(r['scratch'] and r['scratch'] / r['total'], '.1f')}x | {fmt(r['c0'], 'd')} | {used} "
                  f"| {fmt(r['cfresh'], 'd')} | {mem} | {r['verify'] or '-'} |")
        by_size = defaultdict(list)
        for r in runs:
            by_size[r["size"]].append(r)
        print("\n| batch | graph ms | lvcu ms | total ms | graph share | scratch ms | speedup |")
        print("|" + "---|" * 7)
        for size, rs in sorted(by_size.items()):
            g, l, t = (sum(r[k] for r in rs) / len(rs) for k in ("graph", "lvcu", "total"))
            s = [r["scratch"] for r in rs if r["scratch"]]
            s = sum(s) / len(s) if s else None
            print(f"| {size} | {g:.2f} | {l:.2f} | {t:.2f} | {100 * g / t:.0f}% | {fmt(s, '.1f')} "
                  f"| {fmt(s and s / t, '.0f')}x |")


if __name__ == "__main__":
    main()
