#!/usr/bin/env python3
"""Build an undirected graph file plus mixed insert/delete update batches for LVCU.

Output (shared by every LVCU implementation, so all see identical updates):
  <out>.graph        first line "N M", then M lines "u v" (each undirected edge once, u < v)
  <out>.batch.<i>    first line "nDel nIns", then nDel lines "u v", then nIns lines "u v"

Batches are generated one after another against the evolving edge set, so batch i is
valid for the graph obtained after applying batches 0..i-1:
  * deletions are sampled (without replacement) from edges that currently exist,
  * insertions are random vertex pairs that are not currently edges.

Examples:
  gen_batches.py --random 1000 5000 --batches 20 --batch-size 500 --ins-pct 50 --out data/tiny
  gen_batches.py --input com-youtube.ungraph.txt --out data/youtube --batches 0     # clean graph only
  gen_batches.py --input data/youtube.graph --batches 10 --batch-size 100000 \
                 --ins-pct 25 --out data/youtube_100k_25
"""
import argparse
import sys
import time

import numpy as np


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def read_edge_list(path):
    """Read a SNAP-style edge list (comments start with '#' or '%'; extra columns ignored)."""
    data = np.loadtxt(path, dtype=np.int64, comments=("#", "%"), usecols=(0, 1), ndmin=2)
    if path.endswith(".mtx"):
        data = data[1:]  # Matrix Market size line "rows cols nnz"
    return data


def read_graph_file(path):
    """Read a .graph file written by this tool (already clean): returns n, sorted keys."""
    with open(path) as f:
        n, m = (int(x) for x in f.readline().split())
    e = np.loadtxt(path, dtype=np.int64, skiprows=1, ndmin=2) if m else np.empty((0, 2), np.int64)
    lo, hi = np.minimum(e[:, 0], e[:, 1]), np.maximum(e[:, 0], e[:, 1])
    return n, np.unique(lo * n + hi)


def clean(edges):
    """Symmetrize, drop self-loops and duplicates, relabel ids to 0..n-1."""
    u, v = edges[:, 0], edges[:, 1]
    keep = u != v
    lo = np.minimum(u[keep], v[keep])
    hi = np.maximum(u[keep], v[keep])
    ids = np.unique(np.concatenate([lo, hi]))
    lo = np.searchsorted(ids, lo)
    hi = np.searchsorted(ids, hi)
    n = len(ids)
    keys = np.unique(lo * n + hi)
    return n, keys


def random_pairs(rng, n, count):
    """Return up to `count` unique random keys (lo*n+hi, lo<hi)."""
    a = rng.integers(0, n, size=count, dtype=np.int64)
    b = rng.integers(0, n, size=count, dtype=np.int64)
    keep = a != b
    a, b = a[keep], b[keep]
    return np.unique(np.minimum(a, b) * n + np.maximum(a, b))


def random_graph(rng, n, m):
    if m > n * (n - 1) // 2:
        sys.exit(f"cannot place {m} edges on {n} vertices")
    keys = np.empty(0, dtype=np.int64)
    while len(keys) < m:
        keys = np.union1d(keys, random_pairs(rng, n, 2 * (m - len(keys)) + 16))
    return rng.permutation(keys)[:m].copy()


def sample_insertions(rng, n, current, count):
    """`count` unique keys that are not in the sorted array `current`."""
    max_new = n * (n - 1) // 2 - len(current)
    if count > max_new:
        sys.exit(f"cannot insert {count} new edges: only {max_new} non-edges left")
    chosen = np.empty(0, dtype=np.int64)
    while len(chosen) < count:
        cand = random_pairs(rng, n, 2 * (count - len(chosen)) + 16)
        pos = np.searchsorted(current, cand)
        pos[pos == len(current)] = 0
        cand = cand[current[pos] != cand] if len(current) else cand
        chosen = np.union1d(chosen, cand)
    return rng.permutation(chosen)[:count]


def write_pairs(f, keys, n):
    if len(keys) == 0:
        return
    pairs = np.column_stack([keys // n, keys % n])
    np.savetxt(f, pairs, fmt="%d %d")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="edge list file (SNAP format; '#'/'%%' comments)")
    src.add_argument("--random", nargs=2, type=int, metavar=("N", "M"),
                     help="random graph with N vertices and M undirected edges")
    p.add_argument("--out", required=True, help="output prefix")
    p.add_argument("--batches", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=1000, help="changed edges per batch (|Del|+|Ins|)")
    p.add_argument("--ins-pct", type=float, default=50.0, help="percentage of insertions in a batch")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no-graph", action="store_true", help="only write batch files")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    t = time.time()
    if a.random:
        n, m = a.random
        keys = np.sort(random_graph(rng, n, m))
    elif a.input.endswith(".graph"):
        log(f"reading {a.input} ...")
        n, keys = read_graph_file(a.input)
        a.no_graph = True  # never overwrite the input
    else:
        log(f"reading {a.input} ...")
        n, keys = clean(read_edge_list(a.input))
    log(f"graph: n={n} m={len(keys)} ({time.time() - t:.1f}s)")

    if not a.no_graph:
        with open(a.out + ".graph", "w") as f:
            f.write(f"{n} {len(keys)}\n")
            write_pairs(f, keys, n)
        log(f"wrote {a.out}.graph")

    current = keys  # sorted, unique
    n_ins = int(round(a.batch_size * a.ins_pct / 100.0))
    n_del = a.batch_size - n_ins
    for i in range(a.batches):
        nd = min(n_del, len(current))
        dels = current[rng.choice(len(current), size=nd, replace=False)] if nd else np.empty(0, np.int64)
        ins = sample_insertions(rng, n, current, n_ins)
        with open(f"{a.out}.batch.{i}", "w") as f:
            f.write(f"{len(dels)} {len(ins)}\n")
            write_pairs(f, dels, n)
            write_pairs(f, ins, n)
        current = np.sort(np.concatenate([np.setdiff1d(current, dels, assume_unique=True), ins]))
        log(f"batch {i}: del={len(dels)} ins={len(ins)} -> m={len(current)}")


if __name__ == "__main__":
    main()
