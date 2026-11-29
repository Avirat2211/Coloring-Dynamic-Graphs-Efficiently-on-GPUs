#!/usr/bin/env python3
"""Hub-skewed update streams for E4, in the same file format as ../../lvcu/tools/gen_batches.py
(whose readers and writers this script reuses):

  <out>.batch.<i>   first line "nDel nIns", then nDel lines "u v", then nIns lines "u v"

Degrees are recomputed before every batch; "hubs" are the current top --hub-pct % of
vertices by degree.

  hub_del  every change deletes an edge with at least one hub endpoint, so the max degree
           falls fast while the edge count falls slowly (the Part 2 case where a Delta/2
           trigger fires although the graph as a whole barely changes)
  hub_ins  every change inserts an edge whose first endpoint is drawn with probability
           proportional to its degree (preferential attachment) and whose second endpoint is
           uniform: hubs keep growing (Hornet/cuSTINGER move them to bigger blocks, Meerkat
           grows their slab chains)
  hub_mix  --ins-pct % insertions as in hub_ins, the rest deletions as in hub_del: churn
           concentrated on hubs

As in gen_batches.py, insertions are drawn from the non-edges of the graph before the batch,
so a batch never re-inserts an edge it deletes.

Example:
  gen_skewed.py --graph ../lvcu/data/youtube/youtube.graph --mode hub_del --batches 10 \\
                --batch-size 100000 --out data/youtube/yt_hub_del --seed 41
"""
import argparse
import os
import sys
import time

import numpy as np

sys.dont_write_bytecode = True  # never write a __pycache__ into ../../lvcu (kept byte-identical)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "lvcu", "tools"))
import gen_batches as gb  # noqa: E402  (read_graph_file, write_pairs, log)


def degrees(n, keys):
    lo, hi = keys // n, keys % n
    return np.bincount(lo, minlength=n) + np.bincount(hi, minlength=n)


def hub_mask(deg, pct):
    k = max(1, int(np.ceil(len(deg) * pct / 100.0)))
    thr = np.partition(deg, len(deg) - k)[len(deg) - k]
    return deg >= max(thr, 1)


def sample_hub_deletions(rng, n, current, count, hubs):
    lo, hi = current // n, current % n
    cand = np.flatnonzero(hubs[lo] | hubs[hi])
    count = min(count, len(cand))
    return current[rng.choice(cand, size=count, replace=False)] if count else np.empty(0, np.int64)


def sample_pref_insertions(rng, n, current, count, deg):
    """`count` new keys: first endpoint ~ degree, second endpoint uniform."""
    p = deg.astype(np.float64) + 1e-12
    p /= p.sum()
    chosen = np.empty(0, dtype=np.int64)
    while len(chosen) < count:
        want = 2 * (count - len(chosen)) + 16
        a = rng.choice(n, size=want, p=p)
        b = rng.integers(0, n, size=want, dtype=np.int64)
        keep = a != b
        a, b = a[keep], b[keep]
        cand = np.unique(np.minimum(a, b) * n + np.maximum(a, b))
        pos = np.searchsorted(current, cand)
        pos[pos == len(current)] = 0
        cand = cand[current[pos] != cand] if len(current) else cand
        chosen = np.union1d(chosen, cand)
    return rng.permutation(chosen)[:count]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graph", required=True, help=".graph file written by gen_batches.py")
    p.add_argument("--mode", required=True, choices=["hub_del", "hub_ins", "hub_mix"])
    p.add_argument("--out", required=True, help="output prefix")
    p.add_argument("--batches", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=100000)
    p.add_argument("--ins-pct", type=float, default=50.0, help="hub_mix only")
    p.add_argument("--hub-pct", type=float, default=1.0, help="hubs = top this %% of vertices by degree")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    t = time.time()
    n, current = gb.read_graph_file(a.graph)
    gb.log(f"graph: n={n} m={len(current)} ({time.time() - t:.1f}s)")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    if a.mode == "hub_del":
        n_ins = 0
    elif a.mode == "hub_ins":
        n_ins = a.batch_size
    else:
        n_ins = int(round(a.batch_size * a.ins_pct / 100.0))
    n_del = a.batch_size - n_ins

    for i in range(a.batches):
        deg = degrees(n, current)
        hubs = hub_mask(deg, a.hub_pct)
        dels = sample_hub_deletions(rng, n, current, n_del, hubs) if n_del else np.empty(0, np.int64)
        ins = sample_pref_insertions(rng, n, current, n_ins, deg) if n_ins else np.empty(0, np.int64)
        with open(f"{a.out}.batch.{i}", "w") as f:
            f.write(f"{len(dels)} {len(ins)}\n")
            gb.write_pairs(f, dels, n)
            gb.write_pairs(f, ins, n)
        current = np.sort(np.concatenate([np.setdiff1d(current, np.sort(dels), assume_unique=True), ins]))
        gb.log(f"batch {i}: del={len(dels)} ins={len(ins)} hubs={int(hubs.sum())} "
               f"max_deg_before={int(deg.max())} -> m={len(current)}")


if __name__ == "__main__":
    main()
