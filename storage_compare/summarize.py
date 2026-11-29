#!/usr/bin/env python3
"""Summarize storage_compare/results/ into markdown tables (stdout) and PNG figures.

usage: storage_compare/summarize.py [--results DIR] [--figures DIR] [--json FILE]

Per run: the mean over its batches of every timed phase, colors in use at the end
(`distinct`), the from-scratch coloring of the final graph, and GPU memory of the graph.
Per configuration: the mean over runs, and the range of the total time.
  graph  = t_graph_del + t_graph_ins      (graph storage update)
  lvcu   = t_proc_del + t_proc_ins + t_resolve
  total  = graph + lvcu                    (the CSV's t_total)
"""
import argparse
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict

ORDER = ["meerkat", "csr", "csr_rebuild", "hornet", "hornet_dedup", "custinger"]
LABEL = {"meerkat": "Meerkat", "csr": "CSR (merge)", "csr_rebuild": "CSR (rebuild)", "hornet": "Hornet",
         "hornet_dedup": "Hornet (dedup)", "custinger": "cuSTINGER"}
# Fixed categorical slots (dataviz reference palette, validated): color follows the storage.
COLOR = {"meerkat": "#2a78d6", "csr": "#eb6834", "csr_rebuild": "#1baf7a", "hornet": "#eda100",
         "hornet_dedup": "#e87ba4", "custinger": "#e87ba4"}
MARKER = {"meerkat": "o", "csr": "s", "csr_rebuild": "D", "hornet": "^", "hornet_dedup": "v", "custinger": "P"}


def parse(path):
    rows, meta = [], {}
    header = None
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("#"):
                for k, v in re.findall(r"(\w+)=([-\w.<>,+]+)", line):
                    meta.setdefault(k, v)
                if line.startswith("# gpu_mem_mib"):
                    meta["mem_line"] = line
                if line.startswith("# from_scratch"):
                    meta["fresh_distinct"] = int(re.search(r"distinct=(\d+)", line).group(1))
                if line.startswith("# final_coloring"):
                    meta["final_distinct"] = int(re.search(r"distinct=(\d+)", line).group(1))
                    meta["final_max"] = int(re.search(r"max_plus_one=(\d+)", line).group(1))
                continue
            if line.startswith("batch,"):
                header = line.split(",")
                continue
            if header and line:
                rows.append(dict(zip(header, (float(x) for x in line.split(",")))))
    return rows, meta


def mem_parts(meta):
    line = meta.get("mem_line", "")
    vals = dict((k, float(v)) for k, v in re.findall(r"(\w+)=([\d.]+)", line))
    return vals.get("slab_pool", 0.0), vals.get("graph", 0.0)


def graph_mib(meta):
    pool, graph = mem_parts(meta)
    return pool + graph


def run_summary(path):
    rows, meta = parse(path)
    if not rows or "final_distinct" not in meta:
        return None
    m = lambda k: st.mean(r[k] for r in rows)
    graph = m("t_graph_del") + m("t_graph_ins")
    lvcu = m("t_proc_del") + m("t_proc_ins") + m("t_resolve")
    return {
        "graph": graph, "lvcu": lvcu, "total": graph + lvcu,
        "graph_del": m("t_graph_del"), "graph_ins": m("t_graph_ins"),
        "proc_del": m("t_proc_del"), "proc_ins": m("t_proc_ins"), "resolve": m("t_resolve"),
        "rounds": m("rounds"), "distinct": meta["final_distinct"], "max_plus_one": meta["final_max"],
        "fresh": meta.get("fresh_distinct"), "mem_mib": graph_mib(meta), "pool_mib": mem_parts(meta)[0],
        "m": int(meta.get("m", 0)), "n": int(meta.get("n", 0)), "static_ms": float(meta.get("static_ms", 0)),
        "build_ms": float(meta.get("build_ms", 0)),
    }


def collect(results):
    """{kind: {config: {backend: [run summaries]}}}"""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for path in sorted(glob.glob(os.path.join(results, "*", "*", "*.csv"))):
        kind, cfg = path.split(os.sep)[-3:-1]
        backend = os.path.basename(path).rsplit(".", 2)[0]
        s = run_summary(path)
        if s:
            out[kind][cfg][backend].append(s)
    return out


def agg(runs, key):
    vals = [r[key] for r in runs if r.get(key) is not None]
    return st.mean(vals) if vals else float("nan")


def cfg_sort_key(cfg):
    parts = cfg.split("_")
    g = parts[0]
    size = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    pct = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
    return (["youtube", "roadca", "livejournal"].index(g) if g in ("youtube", "roadca", "livejournal") else 9, size, pct, cfg)


def fmt(x, d=2):
    return "-" if x != x else f"{x:.{d}f}"


def table_config(cfg, per_backend, ref="meerkat"):
    lines = [f"#### {cfg}", "",
             "| storage | runs | graph update ms | LVCU ms | total ms (range) | vs Meerkat | colors in use | fresh | graph MiB |",
             "|---|---|---|---|---|---|---|---|---|"]
    ref_total = agg(per_backend[ref], "total") if ref in per_backend else float("nan")
    for b in ORDER:
        runs = per_backend.get(b)
        if not runs:
            continue
        tot = [r["total"] for r in runs]
        lines.append(
            f"| {LABEL[b]} | {len(runs)} | {fmt(agg(runs, 'graph'))} | {fmt(agg(runs, 'lvcu'))} | "
            f"{fmt(st.mean(tot))} ({fmt(min(tot))}-{fmt(max(tot))}) | {fmt(st.mean(tot) / ref_total)}x | "
            f"{fmt(agg(runs, 'distinct'), 1)} | {fmt(agg(runs, 'fresh'), 1)} | {fmt(agg(runs, 'mem_mib'), 0)} |")
    return "\n".join(lines)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#8a8984")
    ax.tick_params(colors="#52514e", labelsize=9)
    ax.grid(True, axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)


def figures(data, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
                         "text.color": "#0b0b0b", "axes.labelcolor": "#52514e"})
    mat = data.get("matrix", {})
    made = []

    # F1: total ms per batch vs batch size (LiveJournal and YouTube, 50% insertions), log-log.
    import math
    for g in ("livejournal", "youtube"):
        cfgs = sorted([c for c in mat if c.startswith(g + "_") and c.endswith("_50")], key=cfg_sort_key)
        if not cfgs:
            continue
        sizes = [int(c.split("_")[1]) for c in cfgs]
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        ends = []
        for b in ["meerkat", "csr", "csr_rebuild", "hornet", "custinger"]:
            ys = [agg(mat[c].get(b, []), "total") for c in cfgs]
            if all(y != y for y in ys):
                continue
            ax.plot(sizes, ys, color=COLOR[b], marker=MARKER[b], markersize=7, linewidth=2)
            ends.append((ys[-1], b))
        # place end labels in log space, at least 0.07 decades apart
        ends.sort()
        placed, last = [], None
        for y, b in ends:
            ly = math.log10(y)
            if last is not None and ly < last + 0.12:
                ly = last + 0.12
            placed.append((y, ly, b))
            last = ly
        for y, ly, b in placed:
            ax.annotate(f"{LABEL[b]}  {y:.1f} ms" if y < 10 else f"{LABEL[b]}  {y:.0f} ms", (sizes[-1], y),
                        xytext=(sizes[-1] * 1.35, 10 ** ly), va="center", fontsize=8.5, color="#0b0b0b",
                        arrowprops=dict(arrowstyle="-", color="#c3c2b7", lw=0.8))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("changed edges per batch (50% insertions)")
        ax.set_ylabel("ms per batch: graph update + LVCU")
        name = "LiveJournal" if g == "livejournal" else "YouTube"
        ax.set_title(f"{name}: Meerkat is fastest end to end at every batch size")
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{s // 1000}K" if s < 1_000_000 else f"{s // 1_000_000}M" for s in sizes])
        ax.minorticks_off()
        ax.set_xlim(sizes[0] / 1.5, sizes[-1] * 9)
        style(ax)
        fig.tight_layout()
        p = os.path.join(outdir, f"total_vs_batch_{g}.png")
        fig.savefig(p, dpi=200)
        plt.close(fig)
        made.append(p)

    # F2: where the time goes (graph update vs LVCU), LiveJournal 100K and 1M at 50%.
    for cfg in ("livejournal_100000_50", "livejournal_1000000_50", "youtube_100000_50"):
        if cfg not in mat:
            continue
        bs = [b for b in ["meerkat", "hornet", "csr", "csr_rebuild", "custinger"] if mat[cfg].get(b)]
        graph = [agg(mat[cfg][b], "graph") for b in bs]
        lvcu = [agg(mat[cfg][b], "lvcu") for b in bs]
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        y = range(len(bs))
        ax.barh(y, graph, color="#2a78d6", height=0.6, label="graph storage update", edgecolor="#fcfcfb", linewidth=2)
        ax.barh(y, lvcu, left=graph, color="#eb6834", height=0.6, label="LVCU kernels", edgecolor="#fcfcfb",
                linewidth=2)
        for i, (gv, lv) in enumerate(zip(graph, lvcu)):
            ax.text(gv + lv, i, f"  {gv + lv:.1f} ms  ({100 * gv / (gv + lv):.0f}% update)", va="center", fontsize=8.5,
                    color="#0b0b0b")
        ax.set_yticks(list(y))
        ax.set_yticklabels([LABEL[b] for b in bs])
        ax.invert_yaxis()
        ax.set_xlabel("ms per batch")
        ax.set_xscale("log")
        size = int(cfg.split("_")[1])
        ax.set_title(f"{'LiveJournal' if cfg.startswith('live') else 'YouTube'}, "
                     f"{size // 1000}K changes per batch: where the time goes")
        style(ax)
        ax.grid(True, axis="x", color="#e6e5e0", linewidth=0.8)
        ax.grid(False, axis="y")
        ax.set_xlim(right=max(g + l for g, l in zip(graph, lvcu)) * 12)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
        fig.tight_layout()
        p = os.path.join(outdir, f"breakdown_{cfg}.png")
        fig.savefig(p, dpi=200)
        plt.close(fig)
        made.append(p)

    # F3: GPU memory of the graph after the build, MiB; Meerkat's pre-reserved slab pool shown apart.
    gs = [g for g in ("youtube", "livejournal") if f"{g}_100000_50" in mat]
    if gs:
        bs = ["meerkat", "csr", "hornet", "custinger"]
        fig, axes = plt.subplots(1, len(gs), figsize=(8.6, 3.8))
        for ax, g in zip(axes if len(gs) > 1 else [axes], gs):
            runs = {b: mat[f"{g}_100000_50"].get(b, []) for b in bs}
            tot = [agg(runs[b], "mem_mib") for b in bs]
            pool = [agg(runs[b], "pool_mib") for b in bs]
            used = [t - p for t, p in zip(tot, pool)]
            xs = range(len(bs))
            ax.bar(xs, used, color=[COLOR[b] for b in bs], width=0.6, edgecolor="#fcfcfb", linewidth=1)
            ax.bar(xs, pool, bottom=used, color=[COLOR[b] for b in bs], alpha=0.3, width=0.6, hatch="//",
                   edgecolor="#fcfcfb", linewidth=1)
            m2 = 2 * runs["csr"][0]["m"]
            for x, t in zip(xs, tot):
                ax.text(x, t, f"{t:,.0f}", ha="center", va="bottom", fontsize=8, color="#0b0b0b")
            ax.set_xticks(list(xs))
            ax.set_xticklabels([f"{LABEL[b]}\n{u * 1048576 / m2:.0f} B/entry" for b, u in zip(bs, used)], fontsize=8)
            ax.set_title({"youtube": "YouTube (6.0M stored entries)", "livejournal": "LiveJournal (69.4M)"}[g],
                         fontsize=10)
            ax.set_ylabel("GPU MiB after the initial build")
            style(ax)
        fig.suptitle("CSR is the most compact; Meerkat also reserves a 1 GB slab pool (hatched)", fontweight="bold",
                     fontsize=11)
        fig.tight_layout()
        p = os.path.join(outdir, "memory_after_build.png")
        fig.savefig(p, dpi=200)
        plt.close(fig)
        made.append(p)
    return made


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(here, "results"))
    ap.add_argument("--figures", default=os.path.join(here, "figures"))
    ap.add_argument("--json", default=os.path.join(here, "summary.json"))
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    data = collect(a.results)
    for kind in ("matrix", "streams"):
        if kind not in data:
            continue
        print(f"\n### {kind}\n")
        for cfg in sorted(data[kind], key=cfg_sort_key):
            print(table_config(cfg, data[kind][cfg]))
            print()
    flat = {kind: {cfg: {b: {k: agg(runs, k) for k in runs[0] if isinstance(runs[0][k], (int, float))}
                         | {"runs": len(runs), "total_min": min(r["total"] for r in runs),
                            "total_max": max(r["total"] for r in runs)}
                         for b, runs in per.items()} for cfg, per in cfgs.items()} for kind, cfgs in data.items()}
    with open(a.json, "w") as f:
        json.dump(flat, f, indent=1, sort_keys=True)
    if not a.no_figures:
        for p in figures(data, a.figures):
            print(f"figure: {p}")


if __name__ == "__main__":
    main()
