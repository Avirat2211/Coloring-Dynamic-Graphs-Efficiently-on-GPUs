# Part 2: color compaction and per-vertex storage compaction on Meerkat

This folder extends Part 1 (`../lvcu`, LVCU on the Meerkat slab-hash graph) with two compactions:

| Compaction | What it reduces | When it runs | Kernel |
|---|---|---|---|
| Colors | colors in use and the highest color | when the max degree Δ drops to Δ/2 (`--color-trigger maxdeg`), or every K batches | relabel + top-down class sweep (`--color-compaction sweep`), or a fresh recoloring (`recolor`) |
| Storage | tombstones and slabs of one vertex | per vertex, when at least half of the slots it used are dead (`dead-half`), or when its degree halves (`deg-half`) | pack the vertex's chains in place and free emptied slabs; optionally rebuild it with fewer buckets (`--shrink-buckets`) |

Part 1 and the Meerkat clone are used read-only:
- the LVCU kernels, `MeerkatView`, `MeerkatCompat` and the file readers come from `../lvcu/include`;
- batches come from `../lvcu/tools/gen_batches.py`;
- `../lvcu` itself is not modified.

`include/lvcc/LVCUEngine.cuh` is the Part 1 orchestration class plus access to the color array; the class in `../lvcu` keeps its colors private.

## What Meerkat does with deleted edges (checked in its code)

- **Delete** writes `TOMBSTONE_KEY` into the slot (`SlabHash/src/concurrent_set/cset_warp_operations.cuh:192`).
- **Insert** only claims `EMPTY_KEY` slots (`slab_hash_helper_methods.cuh:28`), so a deleted slot is never reused, not even when the same edge is inserted again.
- **No slab is ever unlinked or freed**, so a vertex's chains only grow. The Meerkat paper says the same: its deletes are fast because "the deletion operation only flips a valid entry to TOMBSTONE_KEY" and there are no block migrations. Freeing blocks on deletion is Hornet's design.
- **Bug in Meerkat's slab allocator.** `SlabAllocContext::freeUntouched` (`SlabHash/SlabAlloc/src/slab_alloc.cuh:620`) builds its mask as `~((1 << unit) & 0x1F)` instead of `~(1u << (unit & 0x1F))`.
  - Effect: for a slab whose index inside its memory block is 5 or more (about 99.5% of slabs), the mask is all ones and nothing is freed.
  - Meerkat calls it only when an insert allocated a slab and then lost the race to link it. Those slabs leak; this shows up as `pool_used > chain_slabs` in our statistics.
  - Our code clears the bit correctly itself (`FreeSlab` in `StorageCompaction.cuh`). The Meerkat source is unchanged.

## Build

As in Part 1. Needs CUDA 11+ (tested with 13.1) and CMake 3.18+.

```bash
cmake -S . -B build -DLVCU_ALLOC_SUPERBLOCKS=16    # 1 GB slab pool; omit on a big GPU (3 GB pool)
cmake --build build -j
```

Use `-DCMAKE_CUDA_ARCHITECTURES=80` (A100), `70` (V100) or `90` (H100) to build for another GPU.

## Run

```
build/lvcu_compact <graph> <batch-prefix> <numBatches> [options]
```

| Flag | Meaning |
|---|---|
| `--color-trigger T` | `none` (default), `every:K`, `maxdeg[:R]`, `avgdeg[:R]` |
| `--color-compaction M` | `sweep` (default) or `recolor` |
| `--no-process-del` | skip LVCU's eager ProcessDel; lowering colors is then left to compaction |
| `--storage-trigger S` | `none` (default), `dead-half`, `deg-half`, `all` (every vertex every batch; stress test) |
| `--shrink-buckets` | also rebuild compacted vertices with fewer buckets (level 2) |
| `--storage-stats` | walk all slabs after every batch (untimed) and fill `head_slabs`, `chain_slabs`, `pool_used`, `tombstones` |
| `--itr-max`, `--palette-base`, `--load-factor`, `--compare-static` | as in Part 1 |
| `--verify` | checks listed below |

Trigger details:
- `maxdeg:R` and `avgdeg:R` fire when the metric (max degree, or edge count) falls to R × its highest value since the last compaction. The default R = 0.5 is "the degree halved".
- `avgdeg` reacts to the edge count, so a single high-degree vertex cannot drive it.

`--verify` checks, after every batch:
- no edge has same-colored endpoints, both on the host (independent edge set) and on the GPU;
- Meerkat's degree counters match the host copy;
- with storage compaction on: every vertex's neighbor set, read through the same view the LVCU kernels use, equals the host copy, and every compacted vertex holds exactly as many live keys as its degree;
- after a sweep compaction: colors in use did not go up, and max+1 == colors in use.

With no options the program runs exactly the Part 1 algorithm.

CSV columns (one row per batch, times in ms):

| Column | Meaning |
|---|---|
| `t_graph_del`, `t_proc_del`, `t_graph_ins`, `t_proc_ins`, `t_resolve` | as in Part 1 |
| `t_storage` | storage bookkeeping + compaction |
| `t_trigger` | computing the max degree for `maxdeg` |
| `t_color` | color compaction |
| `t_total` | sum of all the above |
| `num_edges`, `max_deg` | after the batch |
| `num_colors`, `distinct` | highest color + 1, colors in use |
| `color_compacted`, `compact_changed` | 1 if compaction ran; vertices whose color it changed |
| `storage_vertices`, `shrunk`, `slabs_freed` | storage compaction work this batch |
| `head_slabs`, `chain_slabs`, `pool_used`, `tombstones` | with `--storage-stats`, else -1 |

## How the kernels work

### Color compaction, `sweep` (`include/lvcc/ColorCompaction.cuh`)

1. **Relabel.** Mark the colors in use, run an exclusive scan, remap: O(n + P). Order is kept, so the coloring stays proper.
2. **Class sweep.** Sort (color, vertex) pairs to bucket the vertices by color. Then for c = P−1 down to 1, one launch over class c: one warp per vertex finds its smallest free color (`MinAvailableColor` from Part 1) and takes it if it is below c.
   - A color class is an independent set, and nothing outside the class changes during its launch, so the class moves in parallel without conflicts. No resolve loop is needed, and colors only go down.
3. **Relabel again**, so max+1 = colors in use.

### Color compaction, `recolor`

LVCU's `Static()` on the current graph: speculative greedy plus the resolve loop. It changes most vertex colors.

### Storage compaction, level 1 (`include/lvcc/StorageCompaction.cuh`)

Candidates:
- `Dead[v]` counts deletions at v since its last compaction, and is updated per batch in O(batch).
- Only endpoints of deleted edges can start to qualify, so only they are checked.

For a candidate, one warp per vertex works through each bucket:
- One pass streams the live keys to the front of the chain, in place: the write position never passes the read position.
- The tail of the last used slab is set to `EMPTY_KEY` and the chain is cut after it.
- Every later slab is reset to `0xFF` and its allocator bit is cleared.

What this keeps valid:
- Inside a chain, EMPTY slots still come after all live keys. Insert relies on this: it stops at the first EMPTY slot.
- Keys stay in their bucket, so Meerkat's per-bucket counters stay valid.
- Head slabs are one `cudaMalloc` array owned by Meerkat. They are packed but never freed; packing turns their tombstones into reusable EMPTY slots.

### Storage compaction, level 2 (`--shrink-buckets`)

Meerkat sizes a vertex's buckets once, from its initial degree (`ceil(deg/(32·LF))`), and every neighbor scan reads all of its head slabs.

For a compacted vertex whose current degree needs fewer buckets, level 2 rebuilds the vertex:
1. Copy its live keys out.
2. Reset all its slabs (chains go back to the pool) and zero its degree and bucket counters.
3. Rewrite its slab-hash context with the smaller bucket count. This uses Meerkat's public `initParameters` on the host, keeping the hash coefficients and head-slab pointer.
4. Re-insert the keys with Meerkat's own `InsertEdges`.

The unused head slabs stay allocated but are no longer scanned. The slab pool is allocated up front by Meerkat, so freeing slabs lowers pool occupancy, not `cudaMemGetInfo`.

## Experiments

```bash
python3 ../lvcu/tools/gen_batches.py --input ../lvcu/data/youtube/youtube.graph --out data/youtube/yt_del \
        --batches 25 --batch-size 100000 --ins-pct 0 --seed 21
python3 ../lvcu/tools/gen_batches.py --input ../lvcu/data/youtube/youtube.graph --out data/youtube/yt_mix \
        --batches 30 --batch-size 100000 --ins-pct 50 --seed 22
python3 ../lvcu/tools/gen_batches.py --input ../lvcu/data/livejournal/livejournal.graph --out data/livejournal/lj_del \
        --batches 30 --batch-size 1000000 --ins-pct 0 --seed 11
python3 ../lvcu/tools/gen_batches.py --input ../lvcu/data/livejournal/livejournal.graph --out data/livejournal/lj_mix \
        --batches 30 --batch-size 1000000 --ins-pct 50 --seed 12
REPEATS=3 tools/run_compact.sh ../lvcu/data/youtube/youtube.graph data/youtube/yt_del 25 results/yt_del
tools/summarize_compact.py results/yt_del results/yt_mix results/lj_del results/lj_mix
```

Why these streams:
- **Deletion-only streams** are where a Δ/2 trigger can fire at all. In the Part 1 runs (10 batches), Δ falls by at most about 14%.
- **50/50 streams** keep the degree flat. There `deg-half` never fires, while dead slots keep piling up.

## Results (RTX 3050 Laptop 4 GB, 1 GB slab pool, 3 runs per variant)

The full tables are produced by `tools/summarize_compact.py results/*`.

How to read them:
- "colors in use" is the mean over 3 runs, with the range in brackets.
- "fresh" is a from-scratch coloring of the final graph.
- Times are ms per batch, averaged.
- "lvcu" = ProcessDel + ProcessIns + Resolve.
- The GPU coloring is not deterministic: identical settings differ by up to about 4 colors between runs on LiveJournal.

### Colors, LiveJournal deletion-only stream

1M deletions per batch, 30 batches. m: 34.7M → 4.7M. Max degree: 14,815 → 2,009.

| variant | compactions | colors in use | max+1 | fresh | vertices changed by compaction | color ms | total ms/batch |
|---|---|---|---|---|---|---|---|
| Part 1 (no compaction) | 0 | 38.7 (36-41) | 45.0 | 24.0 | 0 | 0 | 22.5 |
| Δ/2 trigger, sweep | 2 | 35.3 (35-36) | 36.0 | 24.0 | 0.53M | 1.34 | 23.8 |
| Δ/2 trigger, recolor | 2 | 31.3 (30-33) | 31.3 | 23.3 | 3.14M | 3.10 | 25.2 |
| avg-degree/2 trigger, sweep | 2 | 35.3 (34-38) | 36.3 | 24.7 | 0.53M | 1.33 | 23.7 |
| every 4 batches, sweep | 7 | 33.0 | 33.0 | 24.3 | 0.87M | 5.70 | 27.9 |
| every batch, sweep | 30 | 27.0 (26-28) | 27.0 | 24.7 | 1.17M | 24.0 | 46.0 |
| no ProcessDel + every 4, sweep | 7 | 42.7 (42-44) | 42.7 | 24.3 | 2.91M | 6.32 | 17.6 |

### Colors, LiveJournal 50/50 stream

0.5M deletions + 0.5M insertions per batch, 30 batches. m stays 34.7M. Max degree: 14,815 → 9,649.

| variant | compactions | colors in use | max+1 | fresh | color ms | total ms/batch |
|---|---|---|---|---|---|---|
| Part 1 (no compaction) | 0 | 109.3 (107-111) | 135.0 | 90.3 | 0 | 21.0 |
| Δ/2 trigger, sweep | 0 (never fires) | 110.3 (106-114) | 142.0 | 90.0 | 0 | 21.1 |
| every 4 batches, sweep | 7 | 89.3 (89-90) | 90.0 | 89.3 | 8.87 | 29.8 |
| every batch, sweep | 30 | 84.3 (84-85) | 84.3 | 91.0 | 36.9 | 57.8 |
| no ProcessDel + every 4, sweep | 7 | 96.7 (94-100) | 96.7 | 90.7 | 9.17 | 24.2 |

On YouTube the pattern is the same:
- **Deletion-only:** Part 1 ends with 25.7 colors vs 13.3 fresh. The Δ/2 trigger gives 22.0 with sweep and 15.7 with recolor.
- **50/50:** the Δ/2 trigger never fires. Every-4 sweep gives 36 vs 40 for Part 1, and 29.0 fresh.

### Storage, LiveJournal

| stream | variant | tombstones at end | live entries | chain slabs | head slabs scanned | resolve ms | lvcu ms | storage ms |
|---|---|---|---|---|---|---|---|---|
| deletion-only | none | 60.0M | 9.36M | 9,497 | 5.89M | 1.01 | 11.18 | 0 |
| deletion-only | dead-half | 3.08M | 9.36M | 0 | 5.89M | 1.02 | 11.16 | 6.03 |
| deletion-only | dead-half + shrink | 3.08M | 9.36M | 439 | 4.13M | 0.86 | 10.73 | 15.75 |
| 50/50 | none | 30.0M | 69.4M | 46,493 | 5.89M | 0.95 | 8.12 | 0 |
| 50/50 | dead-half | 28.5M | 69.4M | 46,315 | 5.89M | 0.94 | 8.11 | 3.90 |
| 50/50 | deg-half | 29.4M | 69.4M | 46,364 | 5.89M | 0.94 | 8.11 | 3.85 |

The synthetic `dense` 50/50 stream (2,000 vertices, average degree 200, 40 batches) is where the two storage rules differ most:
- **No compaction:** chain slabs grow from about 200 to 29,274, and tombstones reach 800K, twice the live entries.
- **`deg-half`:** never fires, because degrees stay flat.
- **`dead-half`:** keeps chains near 10K.
- **`all`:** keeps chains near 300.

### What this shows

1. **Colors drift in every kind of stream, but Δ only falls in deletion-heavy ones.**
   - Deletion-only LiveJournal: Δ/2 fired twice in 30 batches. It cost 1.3 ms per batch on average (6% of the batch time; the max-degree check itself is 0.12 ms). It cut the colors in use from 38.7 to 35.3 and the highest color from 45 to 36.
   - 50/50 LiveJournal: Δ/2 never fired, although colors in use ended 21% above a fresh coloring (35% on YouTube).
   - Δ (or the average degree) is a cheap trigger with a clean bound on how often it fires. But it does not track how far the coloring is from a fresh one, because the color count depends on the dense parts of the graph, not on the highest-degree vertices.
2. **How often compaction runs matters more than which kernel runs.** Compacting every 4 batches brought LiveJournal 50/50 down to the fresh-coloring level (89.3 vs 89.3) for +8.9 ms per batch. Compacting every batch went below fresh (84.3), but nearly tripled the batch time (57.8 vs 21.0 ms).
3. **Sweep vs recolor at the same trigger.**
   - Recolor gives fewer colors (31.3 vs 35.3 on LiveJournal deletion-only, 15.7 vs 22.0 on YouTube).
   - But it changes about 6× as many vertex colors (3.1M vs 0.53M), and costs about twice as much per run.
4. **Moving ProcessDel's work into periodic compaction is a real trade-off.**
   - ProcessDel is about 6 of the 8 ms of LVCU time on LiveJournal 50/50.
   - Skipping it and sweeping every 4 batches is faster than Part 1 plus sweeping every 4 batches (24.2 vs 29.8 ms per batch on 50/50), with somewhat more colors (96.7 vs 89.3).
   - Skipping it with only the Δ/2 trigger is bad: on 50/50 the trigger never fires, so colors stay at the initial 341.
5. **Storage: Meerkat's dead space is real, but on these graphs it hardly slows LVCU.**
   - After the LiveJournal deletion stream, 86% of the used slots are tombstones.
   - Per-vertex compaction removes 95% of them, frees every overflow slab, and with `--shrink-buckets` scans 30% fewer head slabs. That makes Resolve 15% faster and the LVCU kernels 4% faster.
   - It does not pay for itself here: 6 ms per batch for level 1, 16 ms for level 2, against a saving of about 0.5 ms.
   - Why: most vertices fit in one or two 128-byte slabs, and a warp reads a whole slab whether its slots are live or dead.
   - Where it should pay: long insert-heavy streams that would otherwise fill the slab pool (see `dense`), algorithms that scan the whole graph often, and high-degree graphs.
6. **`dead-half` vs `deg-half`.** They pick exactly the same vertices under deletions only. Under mixed updates, `deg-half` misses vertices whose dead slots pile up while their degree stays flat (`dense`). On LiveJournal and YouTube, 30 batches of 50/50 only reach about 30% dead slots, so neither rule fires much.

Not done yet: a deletion stream biased toward high-degree vertices (Δ halves while m barely changes). It would show the Δ/2 trigger firing when the coloring has not become looser.
