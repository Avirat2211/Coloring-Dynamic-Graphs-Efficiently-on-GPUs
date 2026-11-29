# LVCU on a dynamic CSR

The same LVCU algorithm as Part 1 (`../lvcu`), with the graph stored in a CSR on the GPU instead of Meerkat. CSR is what the LVCU paper uses ("a modified compressed sparse row (CSR) format in unified memory", Sec. VI); the paper does not say how it is updated, and it does not time the update.

What is shared with Part 1, unchanged and read-only:
- the algorithm class and kernels (`../lvcu/include/lvcu/LVCU.cuh`, `LVCUKernels.cuh`);
- the file readers;
- the per-batch sequence: delete edges, ProcessDel, insert edges, ProcessIns, Resolve;
- the CLI, the CSV columns and the `#` lines;
- the checks in `--verify`.

Only the graph storage differs. Results for all storages are in `../storage_compare`.

## Storage (`include/lvcu_csr/CsrGraph.cuh`)

- `Off[N+1]` and `Adj[M]`, holding both directions of every edge, with each row sorted.
- Vertex ids must be below 2^31: the top bit of an entry marks it as deleted.

| step | what happens | cost |
|---|---|---|
| `ApplyDeletions` | One thread per deleted entry binary-searches its row and sets the top bit. Rows stay searchable, and the view skips marked entries, so ProcessDel sees exactly the graph without the deleted edges. | O(b log d) |
| `ApplyInsertions`, `merge` (default) | Sort the inserted entries; scan the new degrees. Rows with no change are copied by a load-balanced block copy; changed rows are merged by one warp per row. Write into a second buffer and swap. Runs every batch, also with no insertions, so the CSR is compact again after each batch. | O(m + b log b): the whole graph is copied once per batch |
| `ApplyInsertions`, `rebuild` | Expand the CSR to 64-bit (row, col) keys, append the insertions, radix-sort only the bits in use, rebuild the offsets. This is what handing the edge list to a static library costs. | O((m + b) · passes) |

`merge` is a best case for CSR:
- on LiveJournal its copy of the unchanged rows runs at about 170 GB/s on the RTX 3050 (192 GB/s peak);
- per-row warps were first used for all rows: 9.4 ms per batch, latency-bound; splitting changed from unchanged rows brought it to 5.6 ms.

`lvcu::LVCU` keeps its view by value, and rebuilding moves the arrays. So the view holds a device pointer to a small descriptor `{Off, Adj}`, which is rewritten after each rebuild: two extra uniform loads per neighbor scan.

`--um` allocates `Off`/`Adj` with `cudaMallocManaged`, as the paper did; `--prefetch` adds `cudaMemPrefetchAsync` after each rebuild. The unified-memory experiment is E5 in `../explore_experiment`.

## Build and run

```bash
cmake -S . -B build && cmake --build build -j        # -DCMAKE_CUDA_ARCHITECTURES=80 for an A100, ...
build/lvcu_csr <graph> <batch-prefix> <numBatches> [--csr-update merge|rebuild] [--um [--prefetch]]
               [--itr-max K] [--palette-base J] [--verify] [--compare-static]
```

The graphs and batches are Part 1's (`../lvcu/data`). `../storage_compare/run_all.sh` runs the whole matrix for every storage.

`--verify` checks, after every batch:
- no edge has same-colored endpoints (host edge set and GPU count);
- degrees equal the host reference;
- every vertex's neighbor set, read through the same view the LVCU kernels use, equals the reference (`lvcc::CheckAdjacency` from `../lvcu_compact`).

Checked so far, all passing:
- `tiny`, `tiny_del`, `tiny_ins` and `dense` in both update modes;
- YouTube 100K/50%;
- `compute-sanitizer --tool memcheck` on `tiny` and `dense`.

Extra output (`#` lines):
- `graph_live`: offsets + entries;
- `graph_alloc`: everything allocated, including the second buffer and the sort scratch;
- `update_peak`: GPU memory right after an update;
- `missing_deletes`: deletions of edges that were not there; 0 for our batches.
