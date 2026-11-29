# LVCU on dynamic GPU graph structures

This folder holds our code for dynamic vertex-color update. It is based on Khanda et al., "Parallel Vertex Color Update on Large Dynamic Networks" (HiPC'22), Algorithm 1 (LVCU, single GPU).

| Part | Idea | Status |
|------|------|--------|
| 1 | Run LVCU on the Meerkat slab-hash graph (`../Meerkat`, used read-only) instead of CSR. Deletions leave tombstones; the storage is never compacted. | implemented, verified |
| 2 | Deferred color compaction: apply a batch, then run a kernel that cuts the number of colors in use, after every batch or every K batches | design below |

The LVCU kernels (`include/lvcu/LVCUKernels.cuh`) reach the graph only through a small "view": `ForEachNeighborWarp(v, lane, f)` and `Degree(v)` (see `MeerkatView.cuh`). A different storage, such as a CSR baseline, can reuse the algorithm unchanged by providing the same view.

## Build

You need CUDA 11+ (tested with 13.1), CMake 3.18+, and the Meerkat clone next to this folder with its SlabHash submodule fetched:

```bash
git -C ../Meerkat -c url."https://github.com/".insteadOf="git@github.com:" \
    submodule update --init --recursive SlabHash
cmake -S . -B build                           # GPU arch = this machine's GPU
cmake --build build -j
```

| Option | Meaning |
|--------|---------|
| `-DCMAKE_CUDA_ARCHITECTURES=80` | build for another GPU (70 = V100, 80 = A100, 86 = RTX 30xx, 90 = H100) |
| `-DLVCU_ALLOC_SUPERBLOCKS=16` | Meerkat slab pool of about 1 GB instead of the default 48 (about 3 GB). Use it on small GPUs; the 4 GB laptop needs it. |

`include/lvcu/MeerkatCompat.cuh` adds one `atomicCAS` overload. Without it, SlabHash does not compile on new CUDA toolkits. The Meerkat clone itself is unmodified.

## Data

The data is produced by `tools/gen_batches.py`, which needs numpy.

- `<name>.graph`: first line `N M`, then `M` lines `u v`. Each undirected edge appears once; the tool symmetrizes the input, removes duplicates and relabels vertices to `0..N-1`.
- `<prefix>.batch.<i>`: first line `nDel nIns`, then the deleted edges, then the inserted edges.

Batches are generated one after another. Deletions are sampled from edges that exist at that point; insertions are random non-edges.

```bash
python3 tools/gen_batches.py --input snap.txt --out data/g --batches 0     # clean graph only
python3 tools/gen_batches.py --input data/g.graph --out data/g_100k_25 \
        --batches 10 --batch-size 100000 --ins-pct 25 --seed 1
python3 tools/gen_batches.py --random 1000 5000 --batches 20 --batch-size 500 --out data/tiny
```

`tools/run_experiments.sh <edge-list> <name> [binary] [args]` runs the whole (batch size × insertion %) matrix and writes CSVs to `results/<name>/`. The env vars `SIZES`, `PCTS`, `BATCHES` and `SEED` override the defaults. `tools/summarize.py results/<name> ...` turns those CSVs into markdown tables (per run, and averaged per batch size).

Graphs run so far (SNAP): com-YouTube, roadNet-CA, com-LiveJournal. LiveJournal (4.0M vertices, 34.7M edges) needs 2,368 MiB of GPU memory with the 1 GB slab pool, peaking at 2,770 MiB during the initial build.

## Run (Part 1)

```
build/lvcu_meerkat <graph> <batch-prefix> <numBatches> [--itr-max K] [--palette-base J]
                   [--load-factor F] [--verify] [--compare-static]
```

| Flag | Meaning |
|------|---------|
| `--itr-max K` | number of conflict-resolution rounds that also run UpdateNeighbors (Alg. 1 line 9). 0 gives the simple LVCU. |
| `--palette-base J` | first color of the 32-bit SC′ window (the paper's `j`). 0 means first-fit; the window slides up whenever all 32 colors are used. |
| `--verify` | after every batch, check: (1) no edge has same-colored endpoints, using an independent host copy of the edge set; (2) the GPU conflict count is 0; (3) Meerkat's per-vertex degrees match the host copy. Exits non-zero on any failure. |
| `--compare-static` | at the end, recolor the final graph from scratch, as a reference for color quality |

The output is one CSV row per batch; all times are in milliseconds:
- `t_graph_del` / `t_graph_ins`: time to apply the batch to the graph storage
- `t_proc_del` / `t_proc_ins`: time for LVCU's ProcessCE step
- `t_resolve`: time for the conflict-resolution loop
- also: number of resolve rounds, number of recolor operations, `num_colors` (max color + 1), and conflicts (with `--verify`; otherwise -1)

The initial coloring (`Static()`) is a speculative greedy coloring computed with the same kernels. Its time is printed as a `#` comment line and is not counted in the batch rows.

Other `#` lines:
- `gpu_mem_mib`: GPU memory in MiB, split into CUDA context, slab pool, graph and LVCU state, plus the peak during the initial build.
- `final_coloring`: `max_plus_one` (the CSV's `num_colors`) and `distinct`, the colors actually in use. They can differ a lot: LVCU frees colors below the highest one without relabeling. On LiveJournal with 100K batches, the highest color stayed at 337 while 245 colors were in use. Compare color quality using `distinct`.

### How the algorithm maps to kernels

1. ProcessDel runs after Meerkat has deleted the edges. It uses one warp per deleted edge. The endpoint with the higher color takes the other endpoint's color, but only if none of its remaining neighbors has that color. A per-batch claim ensures each vertex is recolored at most once here.
2. ProcessIns runs after Meerkat has inserted the edges. One thread per inserted edge flags the higher-id endpoint when both endpoints have the same color. Then one warp per flagged vertex gives it the minimum available color.
3. Resolve is a frontier loop over the recolored vertices. A vertex recolors itself if a neighbor with a lower id has the same color, so the lowest id in any conflict never moves (this is why the loop converges, Theorem 1 in the paper). A conflicting neighbor with a higher id is pushed into the next frontier. If `--itr-max` is set, the first K rounds also run UpdateNeighbors.

All color reads use `__ldcg` (read from L2) because colors change during a kernel. A stale read can only cost an extra round; it cannot leave a conflict behind.

## Part 2 design: deferred color compaction (next step)

LVCU lowers colors eagerly, one deleted edge at a time (ProcessDel). On our graphs it ends with up to 24% more colors in use than a fresh coloring. On LiveJournal its highest color also stays near the starting value (337) while far fewer colors are in use (245). Part 2 defers this work: apply the batch, then run one compaction kernel after every batch or every K batches.

1. **Relabel.** Renumber the colors in use to 0, 1, 2, … in order. Mark the used colors, run an exclusive scan over the palette, then remap every vertex: O(n + palette). Afterwards the highest color + 1 equals the number of colors in use. The number in use does not change.
2. **Class sweep.** Walk the color classes from the highest down; every vertex of the current class moves to its smallest free color (`MinAvailableColor`).
   - A color class is an independent set, so the whole class moves in parallel without creating conflicts, and no Resolve loop is needed.
   - The smallest free color is at most the current one, so colors never go up. A class that every vertex leaves disappears.
   - It takes one kernel launch per class walked. Finding the smallest free color needs a full neighbor scan with no early exit, so a full sweep reads every neighbor's color: about 3 GB of traffic on LiveJournal, an estimated 15 ms on the RTX 3050 laptop.
   - Scope: the whole graph, or only the endpoints of deleted edges (a batched generalization of ProcessDel that tries the smallest free color, not just the other endpoint's color).
3. **Variants to compare**, on the same batch files:
   - LVCU as now (eager ProcessDel), without compaction;
   - LVCU without ProcessDel, plus compaction every K batches;
   - both together.

   Sweep K ∈ {1, 2, 4, 8}. Measure colors in use, highest color, time per batch including compaction, and the number of vertices whose color changes (stability). Use the from-scratch coloring of the final graph as the color reference.

### Separate: storage compaction (for speed)

Meerkat never removes tombstones, so neighbor scans read dead slots. Before building a storage-compaction pass, measure its upper bound: run the LVCU kernels on the graph after a long update stream, then on a fresh build of the same final graph. Most vertices fit in one 128-byte slab, where tombstones cost no extra reads, so the gain should come mainly from high-degree vertices and long streams.

A CSR baseline (rebuilt every batch, close to Khanda's setup) remains useful for showing what Meerkat saves on graph updates.
