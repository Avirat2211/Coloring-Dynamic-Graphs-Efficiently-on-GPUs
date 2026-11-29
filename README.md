# Coloring Dynamic Graphs Efficiently on GPUs: The Role of Graph Storage

BTech Project, Department of Computer Science and Engineering, SECS, IIT Bhubaneswar

**Avirat Joshi** (23CS01073) · Supervisors: **Dr. Manas Jyoti Kashyop** and **Dr. Debiprasanna Sahoo**

---

A proper vertex coloring of a graph that keeps changing (edges deleted and inserted in batches) has to be repaired after every batch. LVCU ([Khanda et al., HiPC 2022](#references)) does this on the GPU by recoloring only the vertices near the changed edges. The paper stores the graph in a CSR and times only its coloring kernels.

This project asks: **how much of the cost of dynamic coloring is decided by the graph storage rather than the coloring algorithm, and what does kernel-only timing leave out?**

- **Part 1.** LVCU on the Meerkat dynamic graph (per-vertex slab hash tables) instead of CSR.
- **Part 2.** Color compaction (relabel + class sweep, fired by a Δ/2 trigger or every K batches) to undo the extra colors LVCU accumulates, and per-vertex storage compaction of Meerkat's tombstones.
- **E1.** The *same, unmodified* LVCU code on four storages: Meerkat, CSR (two update strategies), Hornet and cuSTINGER.
- **E2–E5.** The hidden graph-update cost, read speed as the storage ages, hub-skewed update streams, and the paper's thread mapping and unified memory.

## Key results

All numbers: RTX 3050 Laptop GPU (4 GB, sm_86), CUDA 13.1, 1 GB Meerkat slab pool; mean of 3 runs (E1, Parts 1–2) or 2 runs (E2–E5).

**The storage update decides the batch time, not the algorithm.** LiveJournal (4.0M vertices, 34.7M edges), 100K edge changes per batch, 50% insertions, ms per batch:

| | Meerkat | CSR merge | CSR rebuild | Hornet | cuSTINGER |
|---|---|---|---|---|---|
| graph update | **1.37** | 6.28 | 63.2 | 3.74 | 64.7 |
| LVCU kernels | 0.95 | 0.81 | 0.82 | 0.91 | 1.01 |
| total | **2.32** | 7.09 | 64.0 | 4.66 | 65.7 |

LVCU itself costs 0.8–1.0 ms on every storage; the update ranges from 1.4 to 65 ms. Meerkat is fastest end to end in 24 of 25 configurations (375 runs, 0 failures), but uses the most memory (2,146 MiB for LiveJournal including its fixed 1 GB pool, vs 392 MiB for CSR).

![Total time per batch vs batch size, LiveJournal](storage_compare/figures/total_vs_batch_livejournal.png)

**Kernel-only timing overstates LVCU's advantage.** Against recoloring from scratch on LiveJournal, LVCU is 471× faster at 10K changes per batch by the paper's metric, but 14× once the CSR update is counted on both sides (84× vs 10× at 100K; 3.9× vs 2.0× at 3M). Recoloring from scratch never wins in the tested range.

![Speedup over recoloring: paper's metric vs end to end](explore_experiment/figures/e2_hidden_cost_livejournal.png)

**Colors drift, and compaction helps only when it fires.**
- LVCU ends with up to 24% more colors in use than a fresh coloring.
- On a deletion-only LiveJournal stream the Δ/2 trigger fires twice in 30 batches and cuts colors in use from 38.7 to 35.3 for +6% time. On 50/50 streams it never fires, although colors end 21% (LiveJournal) to 35% (YouTube) above fresh.
- A full recolor gives fewer colors than the sweep but changes about 6× as many vertex colors and costs about 2× as much.
- On hub-skewed deletions the Δ/2 trigger brings colors from 75 down to the fresh value, 64.

**Storage ageing.** After 30 × 1M deletions on LiveJournal, 86% of Meerkat's used slots are tombstones; per-vertex compaction removes 95% of them and makes Resolve 15% faster, but on these graphs it costs more than it saves. Neighbor scans on Meerkat are 1.33× slower than CSR on a fresh graph and 1.88× after the deletion stream.

**Bugs found along the way**
- Meerkat's slab allocator (`SlabAllocContext::freeUntouched`) builds its mask with the wrong operator precedence and frees nothing for about 99.5% of slabs ([details](lvcu_compact/README.md#what-meerkat-does-with-deleted-edges-checked-in-its-code)).
- Hornet: five bugs fixed to run correctly on CUDA 13 / sm_86, including a host/device mismatch in load-balanced kernels that silently skipped about 4% of deletion work ([details](lvcu_hornet/README.md)).
- cuSTINGER: the deletion compaction kernel hangs on Volta and newer GPUs and loses live edges; it is replaced with a warp-level compaction using the same rule ([details](lvcu_custinger/README.md)).

## Repository layout

| folder | contents |
|---|---|
| [`lvcu/`](lvcu/README.md) | **Part 1.** The LVCU algorithm (`include/lvcu/LVCU.cuh`, `LVCUKernels.cuh`), the Meerkat driver, batch generator. The kernels reach the graph only through a two-function view (`ForEachNeighborWarp`, `Degree`), which is what lets every storage run them unchanged. |
| [`lvcu_compact/`](lvcu_compact/README.md) | **Part 2.** Color compaction (`ColorCompaction.cuh`, `ColorTrigger.h`) and Meerkat storage compaction (`StorageCompaction.cuh`). |
| [`lvcu_csr/`](lvcu_csr/README.md) | LVCU on a dynamic CSR: per-row merge (best case) or full radix-sort rebuild. |
| [`lvcu_hornet/`](lvcu_hornet/README.md) | LVCU on Hornet; `patches/hornet.patch` holds the port and bug fixes. |
| [`lvcu_custinger/`](lvcu_custinger/README.md) | LVCU on cuSTINGER; `patches/custinger.patch` holds the port and the new deletion kernel. |
| [`storage_compare/`](storage_compare/README.md) | **E1.** Runner, raw CSVs, `tables.md`, figures. |
| [`explore_experiment/`](explore_experiment/README.md) | **E2–E5.** One driver per storage, read benchmark, thread-per-vertex kernels, hub-skewed stream generator, raw CSVs, tables, figures. |
| `Meerkat/` | Upstream [Meerkat](https://github.com/meerkat-pkd/Meerkat) as a git submodule, unmodified. |
| `scripts/` | Build, data, verification and experiment scripts for the whole repository. |

Every folder's README documents its design, command-line options, CSV columns and detailed results.

## Getting started

Requirements: an NVIDIA GPU, CUDA 11 or newer (tested with 13.1), CMake 3.18+, a C++17 compiler, git, and Python 3 with `numpy` and `matplotlib` (`pip install -r requirements.txt`).

```bash
git clone https://github.com/Avirat2211/Coloring-Dynamic-Graphs-Efficiently-on-GPUs.git
cd Coloring-Dynamic-Graphs-Efficiently-on-GPUs

scripts/build_all.sh          # Meerkat submodule, Hornet/cuSTINGER (clone + patch), all binaries
scripts/verify_small.sh       # --verify on the small committed graphs, every storage
scripts/get_data.sh           # SNAP graphs + every update stream (seeded; about 6 GB)
scripts/run_all_experiments.sh   # all experiments, then tables and figures
```

`build_all.sh` uses a 1 GB Meerkat slab pool by default (`POOL=16`), which is what a 4 GB GPU needs; on a larger GPU use `POOL=48` (Meerkat's default, about 3 GB). Set `ARCH=80` (A100), `90` (H100), etc. to build for a GPU other than the one in the machine.

Running a single configuration:

```bash
lvcu/build/lvcu_meerkat lvcu/data/youtube/youtube.graph lvcu/data/youtube/youtube_100000_50 10 --verify --compare-static
lvcu_csr/build/lvcu_csr  lvcu/data/youtube/youtube.graph lvcu/data/youtube/youtube_100000_50 10 --csr-update merge
lvcu_compact/build/lvcu_compact lvcu/data/livejournal/livejournal.graph lvcu_compact/data/livejournal/lj_del 30 \
    --color-trigger maxdeg --storage-trigger dead-half
```

Each binary prints one CSV row per batch (times in ms for the graph update and each LVCU step, colors, conflicts) and `#` lines with memory use and the final coloring.

## Method in brief

- **Per batch:** delete edges → ProcessDel → insert edges → ProcessIns → Resolve. Timed with CUDA events; uploading the batch to the GPU is not timed, for any storage.
- **ProcessDel** lowers a vertex's color when a deletion frees a smaller one; **ProcessIns** recolors one endpoint of each new conflicting edge; **Resolve** iterates until no conflicts remain (the lowest id in a conflict keeps its color, so it converges).
- **One warp per vertex or changed edge.** The smallest free color is found with a 32-color bitmask window (the paper's SC′), OR-reduced across the warp.
- **Quality metric:** colors in use (`distinct`), not the highest color + 1, which can be much larger.
- **Correctness:** `--verify` checks, after every batch, zero conflicts against an independent host edge set, degrees, and every neighbor set read through the storage view. All storages pass on the small sets and YouTube; `compute-sanitizer` memcheck is clean.
- **Data:** SNAP com-YouTube, roadNet-CA and com-LiveJournal; batches of 1K–3M changes with 0–100% insertions; deletion-only, 50/50 and hub-skewed streams.

## Limitations

- All measurements come from one laptop GPU.
- The recoloring baseline in E2 is LVCU's own speculative greedy static coloring, not the Kokkos coloring the paper compares against.
- Hornet and cuSTINGER are older releases, ported and patched here, not tuned current versions. The cuSTINGER deletion step is our replacement kernel.
- The CSR update strategy is our own (the paper does not describe one); CSR merge is a best case.
- GPU coloring is nondeterministic: colors in use vary by up to about 4 between identical runs on LiveJournal, and timings by up to about 12%.
- Meerkat's memory figures include its slab pool, reserved up front.

## Next steps

- **Deletions without tombstone build-up:** reuse or reclaim Meerkat's deleted slots so that long deletion-heavy streams do not slow neighbor scans.
- **Fewer colors:** narrow the gap between LVCU's coloring and a fresh one (reduce the chromatic number LVCU maintains).
- **Compaction heuristics:** cheap triggers that track when compacting edges (storage) and colors actually pays off, instead of fixed Δ/2 or every-K rules.

## References

1. A. Khanda, S. Bhowmick, X. Liang, S. K. Das. *Parallel Vertex Color Update on Large Dynamic Networks.* HiPC 2022. doi:10.1109/HiPC56025.2022.00027
2. K. J. Concessao, U. Cheramangalath, M. J. R. Dev, R. Nasre. *Meerkat: A Framework for Dynamic Graph Algorithms on GPUs.* arXiv:2305.17813, 2023. https://github.com/meerkat-pkd/Meerkat
3. F. Busato, O. Green, N. Bombieri, D. A. Bader. *Hornet: An Efficient Data Structure for Dynamic Sparse Graphs and Matrices on GPUs.* HPEC 2018. https://github.com/hornet-gt/hornet
4. O. Green, D. A. Bader. *cuSTINGER: Supporting Dynamic Graph Algorithms for GPUs.* HPEC 2016. https://github.com/cuStinger/cuStinger
5. S. Ashkiani, M. Farach-Colton, J. D. Owens. *A Dynamic Hash Table for the GPU.* IPDPS 2018 (SlabHash).
6. J. Leskovec, A. Krevl. *SNAP Datasets: Stanford Large Network Dataset Collection.* 2014. https://snap.stanford.edu/data
