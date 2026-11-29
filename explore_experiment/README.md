# Extra experiments around LVCU (E2–E5)

These experiments go beyond "same algorithm, different storage" (E1, in `../storage_compare`). Everything here is new code; the storages and the algorithm are used read-only from:
- `../lvcu` (algorithm, Meerkat view);
- `../lvcu_compact` (verification, color compaction binary);
- `../lvcu_csr`, `../lvcu_hornet`, `../lvcu_custinger`.

| id | question |
|---|---|
| E2 | The LVCU paper times only its kernels, and its baseline (static recoloring) is also handed a ready graph. How much of LVCU's speedup is left once the graph update is counted? Where does recoloring from scratch win? |
| E3 | How much GPU memory does each storage use per edge, and how fast can LVCU read neighbors from it as updates age the structure? |
| E4 | What happens when updates concentrate on hub vertices (reallocation, chain growth)? Does the Δ/2 color-compaction trigger of Part 2 fire, and does it help? |
| E5 | The paper maps one thread to each affected vertex and keeps the CSR in unified memory. What do those two choices cost? |

## Code

- `src/xe_driver.cu`: one driver, compiled once per storage: `build/xe_csr`, `xe_hornet`, `xe_custinger`, `xe_meerkat`.
  - It runs the unmodified Part 1 `lvcu::LVCU` with the same per-batch sequence and timer placement as the `lvcu_*` drivers.
  - `--mode recompute` replaces the LVCU steps with a from-scratch coloring (`lvcu::LVCU::Static`, the speculative greedy used for the initial coloring) after the graph update.
  - `--scan-every K` runs the read benchmark after every K-th batch (untimed for LVCU).
  - `--kernels thread` (CSR only) runs `include/xe/ThreadLVCU.cuh`: the same algorithm, one thread per item instead of one warp.
  - `--um [--prefetch]` (CSR only) puts the CSR in `cudaMallocManaged` memory.
  - `--verify` runs the same checks as everywhere else; all modes pass on `tiny`/`dense`.
- `include/xe/Backends.cuh`: thin adapters over the four storages (exactly one per executable).
- `include/xe/ScanBench.cuh`: the read benchmark. One warp per vertex reads every neighbor's color through the storage's view, as Resolve does, over the whole graph; best of 3.
- `tools/gen_skewed.py`: hub-skewed streams. It reuses `../lvcu/tools/gen_batches.py`, writes the same file format, and recomputes the hubs (top 1% by degree) before every batch.
- `tools/make_data.sh`: generates `data/`:
  - extra batch sizes for E2: 1K and 3M on LiveJournal, 1K and 1M on YouTube, all at 50% insertions;
  - six hub streams for E4.
- `tools/run_explore.sh e2|e3|e4|e5|all`: runs everything into `results/`; finished runs are skipped.
- `tools/summarize_explore.py`: tables on stdout, `figures/*.png`, `summary.json`.

```bash
cmake -S . -B build -DLVCU_ALLOC_SUPERBLOCKS=16 && cmake --build build -j   # 16 = 1 GB Meerkat pool (4 GB GPU)
tools/make_data.sh
REPEATS=2 tools/run_explore.sh all          # about 1.5 hours on the RTX 3050 laptop
python3 tools/summarize_explore.py > tables.md
```

## Results (RTX 3050 Laptop 4 GB, CUDA 13.1; full tables in `tables.md`, figures in `figures/`)

### E2: the hidden cost of the graph update (LiveJournal, 50% insertions)

| changes per batch | CSR update | LVCU kernels | static recolor | paper's metric: static / LVCU | end to end on CSR | end to end, best storage each |
|---|---|---|---|---|---|---|
| 1K | 4.9 ms | 0.07 ms | 67.7 ms | 911× | 14.6× | 371× (Meerkat) |
| 10K | 5.1 ms | 0.14 ms | 67.5 ms | 471× | 13.9× | 209× (Meerkat) |
| 100K | 6.3 ms | 0.81 ms | 67.3 ms | 84× | 10.4× | 32× (Meerkat) |
| 1M | 17.8 ms | 7.2 ms | 72.8 ms | 10.1× | 3.6× | 4.3× (Meerkat) |
| 3M | 40.0 ms | 21.8 ms | 84.7 ms | 3.9× | 2.0× | 2.0× (CSR) |

How to read the speedup columns:
- "end to end on CSR" = (CSR update + static) / (CSR update + LVCU);
- "best storage each" = the fastest recompute pipeline over the fastest LVCU pipeline.

Recoloring from scratch never wins in this range. On YouTube, even at 1M changes (a third of the graph) per batch, LVCU is 1.3× faster.

### E3: read speed relative to CSR on the same graph (full neighbor scan)

| storage | fresh LiveJournal | after lj_del (30 × 1M deletions) | after lj_mix (30 × 1M, 50/50) |
|---|---|---|---|
| Meerkat | 1.33× | 1.88× | 1.18× |
| Hornet | 1.10× | 1.20× | 1.10× |
| cuSTINGER | 1.24× | 1.36× | 1.12× |

- On lj_mix, CSR's own scan slows from 13.5 to 22.0 ms at an unchanged edge count, because random insertions destroy the locality of neighbor ids.
- GPU memory: see `../storage_compare/README.md`. On top of that, while updating, CSR needs a second buffer (968 MiB for the whole process on lj_mix); Meerkat stays at 2,400 MiB.

### E4: hub-skewed streams (LiveJournal, 10 × 1M; update + LVCU ms per batch)

| stream | Meerkat | CSR merge | Hornet | cuSTINGER |
|---|---|---|---|---|
| hub_del | 10.4 + 12.4 | 19.5 + 7.4 | 11.1 + 11.5 | 31.8 + 12.0 |
| hub_ins | 14.2 + 3.1 | 15.0 + 2.9 | 15.2 + 3.1 | 148.0 + 3.2 |
| hub_mix | 12.2 + 7.7 | 17.4 + 4.8 | 15.9 + 6.9 | 110.5 + 7.0 |

Color compaction on LiveJournal hub_del (max degree 14,815 → 1,669, edges −27%):
- **No trigger:** ends with 75 colors in use, against 64 for a fresh coloring.
- **Δ/2 (max-degree) trigger:** fires 3 times and ends at 64 colors, at +7.8 ms per batch (+34%).
- **Average-degree trigger:** never fires, because the edge count barely moves.

### E5: the paper's work mapping and unified memory (CSR merge, LVCU ms per batch)

| variant | YouTube 100K | LiveJournal 100K | LiveJournal 1M |
|---|---|---|---|
| warp per vertex, device memory (ours) | 0.66 | 0.81 | 7.23 |
| thread per vertex, device memory | 2.15 | 1.70 | 8.36 |
| warp per vertex, unified memory | 0.65 | 0.81 | 7.23 |
| thread per vertex, unified memory (closest to the paper) | 2.49 | 1.63 | 8.30 |

- Unified memory costs nothing in LVCU's kernels once the data is resident (HMM on Linux).
- It does add 6–16% to the CSR update.
- The thread mapping also ends with more colors on YouTube (57 vs 47).
