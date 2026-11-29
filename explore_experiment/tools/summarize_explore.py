#!/usr/bin/env python3
"""Summarize explore_experiment/results/ (E2-E5): markdown tables on stdout, PNG figures
in figures/, and summary.json.

usage: tools/summarize_explore.py [--no-figures]
"""
import argparse
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")

LABEL = {"meerkat": "Meerkat", "csr": "CSR (merge)", "csr_rebuild": "CSR (rebuild)", "hornet": "Hornet",
         "custinger": "cuSTINGER"}
COLOR = {"meerkat": "#2a78d6", "csr": "#eb6834", "csr_rebuild": "#1baf7a", "hornet": "#eda100",
         "custinger": "#e87ba4"}
MARKER = {"meerkat": "o", "csr": "s", "csr_rebuild": "D", "hornet": "^", "custinger": "P"}
STORAGES = ["meerkat", "csr", "csr_rebuild", "hornet", "custinger"]


def parse(path):
    rows, meta, header = [], {"comments": []}, None
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("#"):
                meta["comments"].append(line)
                for k, v in re.findall(r"(\w+)=([-\w.<>,+]+)", line):
                    meta.setdefault(k, v)
                m = re.search(r"final_coloring: max_plus_one=(\d+) distinct=(\d+)", line)
                if m:
                    meta["final_max"], meta["final_distinct"] = int(m.group(1)), int(m.group(2))
                m = re.search(r"from_scratch_on_final_graph: static_ms=([\d.]+) rounds=\d+ colors=\d+ distinct=(\d+)", line)
                if m:
                    meta["fresh_distinct"] = int(m.group(2))
                m = re.search(r"scan_initial ms=([\d.]+) entries=(\d+)", line)
                if m:
                    meta["scan0_ms"], meta["scan0_entries"] = float(m.group(1)), int(m.group(2))
                m = re.search(r"# build_ms=[\d.]+ gpu_mem_mib context=([\d.]+) graph=([\d.]+)", line)
                if m:
                    meta["graph_mib"] = float(m.group(2))
                continue
            if line.startswith("batch,"):
                header = line.split(",")
                continue
            if header and line:
                rows.append(dict(zip(header, (float(x) for x in line.split(",")))))
    return rows, meta


def runs_of(dirpath):
    out = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(dirpath, "*.csv"))):
        name = os.path.basename(p).rsplit(".", 2)[0]
        rows, meta = parse(p)
        if rows and "final_distinct" in meta:
            out[name].append((rows, meta))
    return out


def mean_batch(runs, key):
    """Mean over runs of the mean over batches."""
    vals = [st.mean(r[key] for r in rows) for rows, _ in runs if rows and key in rows[0]]
    return st.mean(vals) if vals else float("nan")


def fmt(x, d=2):
    return "-" if x != x else f"{x:.{d}f}"


def size_label(s):
    return f"{s // 1000}K" if s < 1_000_000 else f"{s / 1_000_000:g}M"


def setup_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
                         "text.color": "#0b0b0b", "axes.labelcolor": "#52514e"})
    return plt


def style(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#8a8984")
    ax.tick_params(colors="#52514e", labelsize=9)
    ax.grid(True, axis=grid_axis, color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- E2: hidden update cost
def e2(summary, figs):
    base = os.path.join(RES, "e2")
    if not os.path.isdir(base):
        return
    by_graph = defaultdict(dict)
    for d in sorted(glob.glob(os.path.join(base, "*"))):
        g, s = os.path.basename(d).rsplit("_", 1)
        by_graph[g][int(s)] = runs_of(d)
    out = {}
    for g, sizes in by_graph.items():
        print(f"\n### E2 {g}: LVCU against recoloring from scratch, 50% insertions (ms per batch, mean of runs)\n")
        print("| changes/batch | CSR update | LVCU kernels | static recolor | paper's view: static / LVCU | "
              "end to end on CSR: (update+static) / (update+LVCU) | best dynamic pipeline | best recompute pipeline | "
              "end to end, best of each |")
        print("|---|---|---|---|---|---|---|---|---|")
        rows_out = []
        for s in sorted(sizes):
            R = sizes[s]
            g_of = lambda v: mean_batch(R.get(v, []), "t_graph_del") + mean_batch(R.get(v, []), "t_graph_ins")
            lv_of = lambda v: (mean_batch(R.get(v, []), "t_proc_del") + mean_batch(R.get(v, []), "t_proc_ins")
                               + mean_batch(R.get(v, []), "t_resolve"))
            st_of = lambda v: mean_batch(R.get(v, []), "t_static")
            g_csr, lvcu_csr, static = g_of("csr_lvcu"), lv_of("csr_lvcu"), st_of("csr_recompute")
            dyn = {b: g_of(f"{b}_lvcu") + lv_of(f"{b}_lvcu") for b in STORAGES}
            rec = {b: g_of(f"{b}_recompute") + st_of(f"{b}_recompute") for b in STORAGES}
            bd = min((b for b in dyn if dyn[b] == dyn[b]), key=lambda b: dyn[b])
            br = min((b for b in rec if rec[b] == rec[b]), key=lambda b: rec[b])
            row = {"size": s, "csr_update": g_csr, "lvcu_csr": lvcu_csr, "static": static,
                   "paper_speedup": static / lvcu_csr,
                   "csr_e2e_speedup": (g_csr + static) / (g_csr + lvcu_csr),
                   "best_dyn": bd, "best_dyn_ms": dyn[bd], "best_rec": br, "best_rec_ms": rec[br],
                   "best_e2e_speedup": rec[br] / dyn[bd], "dyn": dyn, "rec": rec,
                   "rebuild_static": rec["csr_rebuild"]}
            rows_out.append(row)
            print(f"| {size_label(s)} | {fmt(g_csr)} | {fmt(lvcu_csr)} | {fmt(static)} | {fmt(row['paper_speedup'], 1)}x | "
                  f"{fmt(row['csr_e2e_speedup'], 1)}x | {fmt(dyn[bd])} ({LABEL[bd]}) | {fmt(rec[br])} ({LABEL[br]}) | "
                  f"{fmt(row['best_e2e_speedup'], 1)}x |")
        print("\nAll pipelines, ms per batch (update + LVCU | update + static recolor):\n")
        print("| changes/batch | " + " | ".join(LABEL[b] for b in STORAGES) + " |")
        print("|---|" + "---|" * len(STORAGES))
        for r in rows_out:
            print(f"| {size_label(r['size'])} | " + " | ".join(f"{fmt(r['dyn'][b])} / {fmt(r['rec'][b])}" for b in STORAGES) + " |")
        out[g] = rows_out
        if figs is not None and rows_out:
            plt = figs
            xs = [r["size"] for r in rows_out]
            fig, ax = plt.subplots(figsize=(7.0, 4.2))
            ax.axhline(1, color="#8a8984", lw=1, ls="--")
            ax.text(xs[0], 1.08, "below this line, recoloring from scratch wins", fontsize=8.5, color="#52514e")
            for key, lab, col, mk in [("paper_speedup", "as the paper measures it (kernels only, no graph update)", "#8a8984", "o"),
                                      ("csr_e2e_speedup", "end to end on CSR (both pay the CSR update)", "#eb6834", "s"),
                                      ("best_e2e_speedup", "end to end, best storage for each side", "#2a78d6", "D")]:
                ys = [r[key] for r in rows_out]
                ax.plot(xs, ys, color=col, marker=mk, lw=2, ms=7, label=lab)
                for i, (x, y) in enumerate(zip(xs, ys)):
                    if x == 10000 or (i == len(xs) - 1 and key != "best_e2e_speedup"):
                        ax.annotate(f"{y:.0f}x" if y >= 10 else f"{y:.1f}x", (x, y), xytext=(0, 7),
                                    textcoords="offset points", ha="center", fontsize=8, color="#0b0b0b")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(xs)
            ax.set_xticklabels([size_label(x) for x in xs])
            ax.set_xlabel("changed edges per batch (50% insertions)")
            ax.set_ylabel("speedup of LVCU over recoloring from scratch")
            ax.set_title(f"{'LiveJournal' if g == 'livejournal' else 'YouTube'}: counting the graph update "
                         "shrinks LVCU's advantage")
            style(ax)
            ax.legend(frameon=False, fontsize=8, loc="upper right")
            fig.tight_layout()
            p = os.path.join(FIG, f"e2_hidden_cost_{g}.png")
            fig.savefig(p, dpi=200)
            plt.close(fig)
            print(f"\nfigure: {p}")
    summary["e2"] = out


# ---------------------------------------------------------------- E3: read path
def e3(summary, figs):
    """Scan time of each storage divided by CSR's on the same graph after the same batch.
    Absolute neighbor throughput is not comparable across a stream: deletions leave the
    per-vertex overhead behind, and random insertions erode locality for every storage."""
    base = os.path.join(RES, "e3")
    if not os.path.isdir(base):
        return
    out = {}
    for d in sorted(glob.glob(os.path.join(base, "*"))):
        name = os.path.basename(d)
        R = runs_of(d)
        if "csr" not in R:
            continue
        scans = {}
        for b in ["meerkat", "csr", "hornet", "custinger"]:
            if b in R:
                rows, meta = R[b][0]
                scans[b] = [meta["scan0_ms"]] + [r["scan_ms"] for r in rows if r["scan_ms"] > 0]
        csr = scans["csr"]
        print(f"\n### E3 {name}: full neighbor scan, ms (one warp per vertex reads every neighbor's color), "
              "and relative to CSR on the same graph\n")
        print("| storage | graph MiB after build | GPU MiB at end (whole process) | scan ms before | scan ms at end | "
              "vs CSR before | vs CSR at end |")
        print("|---|---|---|---|---|---|---|")
        series = {}
        for b, sc in scans.items():
            rows, meta = R[b][0]
            ratio = [x / y for x, y in zip(sc, csr)]
            series[b] = ratio
            print(f"| {LABEL[b]} | {fmt(meta.get('graph_mib', float('nan')), 0)} | {fmt(rows[-1]['gpu_mib'], 0)} | "
                  f"{fmt(sc[0])} | {fmt(sc[-1])} | {fmt(ratio[0])}x | {fmt(ratio[-1])}x |")
        out[name] = {"scan_ms": scans, "ratio_to_csr": series}
        if figs is not None:
            plt = figs
            fig, ax = plt.subplots(figsize=(6.6, 3.9))
            ax.axhline(1, color="#8a8984", lw=1, ls="--")
            ax.text(0, 1.01, "CSR", fontsize=8.5, color="#52514e", va="bottom")
            for b in ["meerkat", "hornet", "custinger"]:
                if b in series:
                    ys = series[b]
                    ax.plot(range(len(ys)), ys, color=COLOR[b], marker=MARKER[b], markevery=5, lw=2, ms=6)
                    ax.annotate(f"{LABEL[b]}  {ys[-1]:.2f}x", (len(ys) - 1, ys[-1]), xytext=(6, 0),
                                textcoords="offset points", va="center", fontsize=8.5)
            ax.set_xlabel("batches applied")
            ax.set_ylabel("full neighbor scan time / CSR's")
            ax.set_xlim(0, len(csr) - 1 + (len(csr) - 1) * 0.35)
            ax.set_title(f"{name}: read time relative to CSR on the same graph")
            style(ax)
            fig.tight_layout()
            p = os.path.join(FIG, f"e3_read_path_{name}.png")
            fig.savefig(p, dpi=200)
            plt.close(fig)
            print(f"\nfigure: {p}")
    summary["e3"] = out


# ---------------------------------------------------------------- E4: skewed streams
def e4(summary, figs):
    base = os.path.join(RES, "e4")
    out = {}
    if os.path.isdir(base):
        for d in sorted(glob.glob(os.path.join(base, "*"))):
            name = os.path.basename(d)
            R = runs_of(d)
            print(f"\n### E4 {name} (mean of runs; ms per batch)\n")
            print("| storage | graph update ms | LVCU ms | total ms | max graph-update batch ms | GPU MiB start -> end | "
                  "colors in use | fresh | neighbors/us at end |")
            print("|---|---|---|---|---|---|---|---|---|")
            out[name] = {}
            for b in ["meerkat", "csr", "hornet", "custinger"]:
                if b not in R:
                    continue
                runs = R[b]
                gr = mean_batch(runs, "t_graph_del") + mean_batch(runs, "t_graph_ins")
                lv = mean_batch(runs, "t_proc_del") + mean_batch(runs, "t_proc_ins") + mean_batch(runs, "t_resolve")
                worst = st.mean(max(r["t_graph_del"] + r["t_graph_ins"] for r in rows) for rows, _ in runs)
                rows, meta = runs[0]
                scans = [r for r in rows if r["scan_ms"] > 0]
                thr = scans[-1]["scan_entries"] / scans[-1]["scan_ms"] / 1000.0 if scans else float("nan")
                distinct = st.mean(m["final_distinct"] for _, m in runs)
                fresh = st.mean(m.get("fresh_distinct", float("nan")) for _, m in runs)
                out[name][b] = {"graph": gr, "lvcu": lv, "total": gr + lv, "worst_graph": worst,
                                "mib0": rows[0]["gpu_mib"], "mib1": rows[-1]["gpu_mib"], "distinct": distinct,
                                "fresh": fresh, "scan_thr": thr}
                print(f"| {LABEL[b]} | {fmt(gr)} | {fmt(lv)} | {fmt(gr + lv)} | {fmt(worst)} | "
                      f"{fmt(rows[0]['gpu_mib'], 0)} -> {fmt(rows[-1]['gpu_mib'], 0)} | {fmt(distinct, 1)} | "
                      f"{fmt(fresh, 1)} | {fmt(thr, 0)} |")
    base = os.path.join(RES, "e4_compact")
    if os.path.isdir(base):
        for d in sorted(glob.glob(os.path.join(base, "*"))):
            name = os.path.basename(d)
            R = runs_of(d)
            print(f"\n### E4 color compaction on {name} (Part 2 binary, Meerkat)\n")
            print("| color trigger | compactions | colors in use | max+1 | fresh | max degree start -> end | "
                  "edges start -> end | color ms/batch | total ms/batch |")
            print("|---|---|---|---|---|---|---|---|---|")
            out.setdefault("compaction", {})[name] = {}
            for v in ["none", "maxdeg", "avgdeg"]:
                if v not in R:
                    continue
                runs = R[v]
                comp = st.mean(sum(r["color_compacted"] for r in rows) for rows, _ in runs)
                distinct = st.mean(m["final_distinct"] for _, m in runs)
                mx = st.mean(m["final_max"] for _, m in runs)
                fresh = st.mean(m.get("fresh_distinct", float("nan")) for _, m in runs)
                rows = runs[0][0]
                cms, tms = mean_batch(runs, "t_color"), mean_batch(runs, "t_total")
                out["compaction"][name][v] = {"compactions": comp, "distinct": distinct, "max_plus_one": mx,
                                              "fresh": fresh, "color_ms": cms, "total_ms": tms}
                print(f"| {v} | {fmt(comp, 1)} | {fmt(distinct, 1)} | {fmt(mx, 1)} | {fmt(fresh, 1)} | "
                      f"{int(rows[0]['max_deg'])} -> {int(rows[-1]['max_deg'])} | {int(rows[0]['num_edges'])} -> "
                      f"{int(rows[-1]['num_edges'])} | {fmt(cms)} | {fmt(tms)} |")
    summary["e4"] = out
    if figs is not None and out:
        plt = figs
        names = [n for n in ["yt_hub_del", "yt_hub_ins", "yt_hub_mix", "lj_hub_del", "lj_hub_ins", "lj_hub_mix"]
                 if n in out]
        if names:
            fig, ax = plt.subplots(figsize=(8.0, 3.8))
            bs = ["meerkat", "csr", "hornet", "custinger"]
            w = 0.2
            for j, b in enumerate(bs):
                vals = [out[n].get(b, {}).get("graph", float("nan")) for n in names]
                ax.bar([i + (j - 1.5) * w for i in range(len(names))], vals, width=w * 0.9, color=COLOR[b],
                       label=LABEL[b], edgecolor="#fcfcfb", linewidth=1)
            ax.set_yscale("log")
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels([n.replace("_", " ") for n in names])
            ax.set_ylabel("graph update ms per batch")
            ax.set_title("Updates concentrated on hub vertices")
            style(ax)
            ax.legend(frameon=False, fontsize=8.5, ncol=4)
            fig.tight_layout()
            p = os.path.join(FIG, "e4_skewed_update.png")
            fig.savefig(p, dpi=200)
            plt.close(fig)
            print(f"\nfigure: {p}")


# ---------------------------------------------------------------- E5: paper-faithful setup
def e5(summary, figs):
    base = os.path.join(RES, "e5")
    if not os.path.isdir(base):
        return
    out = {}
    names = {"warp_device": "warp per vertex, device memory (ours)", "thread_device": "thread per vertex, device memory",
             "warp_um": "warp per vertex, unified memory", "warp_um_prefetch": "warp, unified memory + prefetch",
             "thread_um": "thread per vertex, unified memory (closest to the paper)"}
    for d in sorted(glob.glob(os.path.join(base, "*"))):
        cfg = os.path.basename(d)
        R = runs_of(d)
        print(f"\n### E5 {cfg} (CSR merge; ms per batch, mean of runs)\n")
        print("| variant | ProcessDel | ProcessIns | Resolve | LVCU total | vs ours | graph update | rounds | colors in use |")
        print("|---|---|---|---|---|---|---|---|---|")
        out[cfg] = {}
        ref = None
        for v in ["warp_device", "thread_device", "warp_um", "warp_um_prefetch", "thread_um"]:
            if v not in R:
                continue
            runs = R[v]
            pd, pi, rs = mean_batch(runs, "t_proc_del"), mean_batch(runs, "t_proc_ins"), mean_batch(runs, "t_resolve")
            lv = pd + pi + rs
            ref = ref if ref is not None else lv
            gr = mean_batch(runs, "t_graph_del") + mean_batch(runs, "t_graph_ins")
            out[cfg][v] = {"proc_del": pd, "proc_ins": pi, "resolve": rs, "lvcu": lv, "graph": gr,
                           "rounds": mean_batch(runs, "rounds"),
                           "distinct": st.mean(m["final_distinct"] for _, m in runs)}
            print(f"| {names[v]} | {fmt(pd)} | {fmt(pi)} | {fmt(rs)} | {fmt(lv)} | {fmt(lv / ref)}x | {fmt(gr)} | "
                  f"{fmt(out[cfg][v]['rounds'], 1)} | {fmt(out[cfg][v]['distinct'], 1)} |")
    summary["e5"] = out
    if figs is not None and out:
        plt = figs
        cfgs = [c for c in ["youtube_100000_50", "livejournal_100000_50", "livejournal_1000000_50"] if c in out]
        vs = ["thread_device", "warp_um", "thread_um"]
        lab = {"thread_device": "thread per vertex", "warp_um": "unified memory",
               "thread_um": "thread per vertex + unified memory (the paper's setup)"}
        cols = {"thread_device": "#eb6834", "warp_um": "#1baf7a", "thread_um": "#eda100"}
        fig, ax = plt.subplots(figsize=(7.2, 3.9))
        w = 0.25
        ax.axhline(1, color="#8a8984", lw=1, ls="--")
        for j, v in enumerate(vs):
            vals = [out[c][v]["lvcu"] / out[c]["warp_device"]["lvcu"] for c in cfgs]
            xs = [i + (j - 1) * w for i in range(len(cfgs))]
            ax.bar(xs, vals, width=w * 0.9, color=cols[v], label=lab[v], edgecolor="#fcfcfb", linewidth=1)
            for x, y in zip(xs, vals):
                ax.text(x, y + 0.04, f"{y:.2f}x", ha="center", va="bottom", fontsize=8, color="#0b0b0b")
        ax.plot([], [], color="#8a8984", lw=1, ls="--", label="ours: warp per vertex, device memory = 1x")
        ax.set_xticks(range(len(cfgs)))
        ax.set_xticklabels([{"youtube_100000_50": "YouTube, 100K", "livejournal_100000_50": "LiveJournal, 100K",
                             "livejournal_1000000_50": "LiveJournal, 1M"}[c] for c in cfgs])
        ax.set_ylim(0, max(out[c]["thread_um"]["lvcu"] / out[c]["warp_device"]["lvcu"] for c in cfgs) * 1.2)
        ax.set_ylabel("LVCU time / ours")
        ax.set_title("The paper's thread-per-vertex mapping makes LVCU up to 3.8x slower")
        style(ax)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        fig.tight_layout()
        p = os.path.join(FIG, "e5_mapping_memory.png")
        fig.savefig(p, dpi=200)
        plt.close(fig)
        print(f"\nfigure: {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    plt = None
    if not a.no_figures:
        os.makedirs(FIG, exist_ok=True)
        plt = setup_plt()
    summary = {}
    for f in (e2, e3, e4, e5):
        f(summary, plt)
    with open(os.path.join(HERE, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, sort_keys=True, default=str)


if __name__ == "__main__":
    main()
